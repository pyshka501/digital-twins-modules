"""
Module 3b — Wav2Lip Runner
===========================
Generates lip-synced video clips for every slide using the Wav2Lip model.

Pipeline per slide
------------------
1. **Loop** the reference video to match the duration of the slide's audio.
2. **Infer** Wav2Lip to replace lip movement with audio-driven motion.
3. **Return** a list of output video paths (None for empty slides).

Wav2Lip is used as a library rather than a subprocess so that the face
detector and Wav2Lip model stay loaded across all slides (significant
speed-up compared to launching a new process per slide).

Requirements
------------
Clone Wav2Lip into a subdirectory `wav2lip/` relative to this repo root,
or set the PYTHONPATH accordingly:
    git clone https://github.com/Rudrabha/Wav2Lip wav2lip

V100 notes
----------
* The V100 has 32 GB HBM2 — more than enough for Wav2Lip + face detection.
* Use `wav2lip_batch_size=128` and `face_det_batch_size=16` for best
  throughput on a single V100.
* float16 inference is NOT used here because Wav2Lip's BatchNorm layers
  are numerically unstable in fp16.
"""
from __future__ import annotations

import logging
import os
import sys
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ── FFmpeg helpers ────────────────────────────────────────────────────────────

def _get_audio_duration(audio_path: Path) -> float:
    """Return duration of *audio_path* in seconds via ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(result.stdout.strip())


def _get_video_duration(video_path: Path) -> float:
    """Return duration of *video_path* in seconds via ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(result.stdout.strip())


def _loop_video_to_duration(
    src_video: Path,
    target_duration: float,
    output_path: Path,
) -> None:
    """Loop *src_video* seamlessly until it covers *target_duration* seconds.

    Strategy: use ffmpeg's `-stream_loop` flag for exact-frame looping,
    then cut to target duration.  The result has no audio track.
    """
    # Calculate how many full loops are needed (ceiling)
    src_dur = _get_video_duration(src_video)
    n_loops = max(1, int(np.ceil(target_duration / src_dur)))

    cmd = [
        "ffmpeg", "-y",
        "-stream_loop", str(n_loops),
        "-i", str(src_video),
        "-t", str(target_duration),
        "-an",                          # no audio — Wav2Lip adds it
        "-c:v", "libx264",
        "-preset", "fast",
        "-pix_fmt", "yuv420p",
        str(output_path),
    ]
    logger.debug("Looping video: %s", " ".join(cmd))
    subprocess.run(cmd, check=True, capture_output=True)


def _merge_audio_into_video(
    video_path: Path,
    audio_path: Path,
    output_path: Path,
) -> None:
    """Mux *audio_path* into *video_path*, replacing any existing audio."""
    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-i", str(audio_path),
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        str(output_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)


# ── Wav2Lip inference wrapper ────────────────────────────────────────────────

class Wav2LipRunner:
    """Wraps Wav2Lip inference for batch slide processing.

    Usage::

        runner = Wav2LipRunner(cfg.wav2lip, wav2lip_repo="wav2lip/")
        runner.load_models()
        video_paths = runner.generate_all(audio_paths, ref_video, output_dir)
    """

    def __init__(self, cfg, wav2lip_repo: str | Path = "wav2lip"):
        from config import Wav2LipConfig
        self.cfg: Wav2LipConfig = cfg
        self.wav2lip_repo = Path(wav2lip_repo)
        self._face_detector = None
        self._wav2lip_model = None

    def load_models(self) -> None:
        """Load face detector and Wav2Lip weights into GPU memory."""
        repo = str(self.wav2lip_repo.resolve())
        if repo not in sys.path:
            sys.path.insert(0, repo)

        import torch
        from models import Wav2Lip
        from batch_face import RetinaFace

        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Loading Wav2Lip checkpoint: %s  (device=%s)", self.cfg.checkpoint_path, device)

        checkpoint = torch.load(self.cfg.checkpoint_path, map_location=device)
        model = Wav2Lip()
        # Strip 'module.' prefix if saved from DataParallel
        state = {k.replace("module.", ""): v for k, v in checkpoint["state_dict"].items()}
        model.load_state_dict(state)
        model = model.to(device).eval()
        self._wav2lip_model = model

        self._face_detector = RetinaFace(gpu_id=0 if device == "cuda" else -1)
        self._device = device
        logger.info("Wav2Lip models loaded.")

    # ── Core inference ────────────────────────────────────────────────────────

    def _run_wav2lip(
        self,
        face_video: Path,
        audio_path: Path,
        output_path: Path,
    ) -> None:
        """Run Wav2Lip inference on a single (video, audio) pair.

        This reproduces the core logic of Wav2Lip's `inference.py` but
        keeps the models in memory between calls.
        """
        import torch
        import cv2
        import audio as wav2lip_audio   # wav2lip/audio.py

        # Load mel spectrogram
        wav = wav2lip_audio.load_wav(str(audio_path), 16000)
        mel = wav2lip_audio.melspectrogram(wav)

        mel_step_size = 16
        fps = 25

        # Load video frames
        cap = cv2.VideoCapture(str(face_video))
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()

        if not frames:
            raise ValueError(f"No frames in video: {face_video}")

        # Detect faces
        batch_size = self.cfg.face_det_batch_size
        face_det_results = []
        for i in range(0, len(frames), batch_size):
            batch = frames[i : i + batch_size]
            preds = self._face_detector(batch, cv=True)
            for j, pred in enumerate(preds):
                if pred is None or len(pred) == 0:
                    # No face — use full frame
                    face_det_results.append((frames[i + j], (0, 0, frame_w, frame_h)))
                else:
                    # Use the largest face bbox
                    boxes = pred[0]  # shape (N, 5)
                    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                    best = boxes[areas.argmax()]
                    x1, y1, x2, y2 = int(best[0]), int(best[1]), int(best[2]), int(best[3])
                    # Apply pads
                    pad_u, pad_d, pad_l, pad_r = self.cfg.pads
                    y1 = max(0, y1 - pad_u)
                    y2 = min(frame_h, y2 + pad_d)
                    x1 = max(0, x1 - pad_l)
                    x2 = min(frame_w, x2 + pad_r)
                    face_det_results.append((frames[i + j], (y1, y2, x1, x2)))

        # Build mel chunks
        mel_chunks = []
        for i in range(len(frames)):
            mel_idx_multiplier = 80.0 / fps
            start_idx = int(i * mel_idx_multiplier)
            if start_idx + mel_step_size > mel.shape[1]:
                mel_chunks.append(mel[:, -mel_step_size:])
            else:
                mel_chunks.append(mel[:, start_idx : start_idx + mel_step_size])

        # Truncate to mel length
        n = min(len(mel_chunks), len(face_det_results))
        face_det_results = face_det_results[:n]
        mel_chunks = mel_chunks[:n]

        # Write output
        tmp_avi = output_path.with_suffix(".tmp.avi")
        out = cv2.VideoWriter(
            str(tmp_avi),
            cv2.VideoWriter_fourcc(*"DIVX"),
            fps,
            (frame_w, frame_h),
        )

        wav2lip_bs = self.cfg.wav2lip_batch_size
        for i in range(0, n, wav2lip_bs):
            img_batch = []
            mel_batch = []
            orig_faces = []
            coords = []

            for frame, (y1, y2, x1, x2) in face_det_results[i : i + wav2lip_bs]:
                face = cv2.resize(frame[y1:y2, x1:x2], (96, 96))
                img_batch.append(face)
                orig_faces.append(frame.copy())
                coords.append((y1, y2, x1, x2))

            for mc in mel_chunks[i : i + wav2lip_bs]:
                mel_batch.append(mc.T)

            img_batch_np = np.stack(img_batch).astype(np.float32) / 255.0
            img_batch_np = img_batch_np.transpose(0, 3, 1, 2)   # BHWC → BCHW
            mel_batch_np = np.stack(mel_batch)[..., np.newaxis]  # B×T×80 → B×T×80×1

            img_t = torch.from_numpy(img_batch_np).to(self._device)
            mel_t = torch.from_numpy(mel_batch_np.transpose(0, 3, 1, 2)).float().to(self._device)

            with torch.no_grad():
                pred = self._wav2lip_model(mel_t, img_t)

            pred_np = (pred.cpu().numpy().transpose(0, 2, 3, 1) * 255).astype(np.uint8)

            for j, (pred_face, orig_frame, (y1, y2, x1, x2)) in enumerate(
                zip(pred_np, orig_faces, coords)
            ):
                pred_resized = cv2.resize(pred_face, (x2 - x1, y2 - y1))
                orig_frame[y1:y2, x1:x2] = pred_resized
                out.write(orig_frame)

        out.release()

        # Mux audio into video
        _merge_audio_into_video(tmp_avi, audio_path, output_path)
        tmp_avi.unlink(missing_ok=True)

    # ── Public API ────────────────────────────────────────────────────────────

    def generate_all(
        self,
        audio_paths: List[Optional[Path]],
        reference_video: str | Path,
        output_dir: str | Path,
    ) -> List[Optional[Path]]:
        """Generate a lip-synced video per slide.

        Args:
            audio_paths:      TTS output list (None for empty slides).
            reference_video:  Source video of the person to animate.
            output_dir:       Directory to save per-slide MP4 files.

        Returns:
            List of output video Paths (None for empty slides).
        """
        if self._wav2lip_model is None:
            raise RuntimeError("Call load_models() before generate_all().")

        ref_video = Path(reference_video)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        output_paths: list[Optional[Path]] = []

        for slide_idx, audio_path in enumerate(audio_paths):
            slide_num = slide_idx + 1

            if audio_path is None:
                logger.info("Slide %d: no audio — skipping Wav2Lip.", slide_num)
                output_paths.append(None)
                continue

            logger.info("Slide %d: running Wav2Lip…", slide_num)

            out_video = out_dir / f"slide_{slide_num:03d}_avatar.mp4"

            with tempfile.TemporaryDirectory() as tmpdir:
                looped_video = Path(tmpdir) / "looped.mp4"
                audio_dur = _get_audio_duration(audio_path)
                _loop_video_to_duration(ref_video, audio_dur, looped_video)
                self._run_wav2lip(looped_video, audio_path, out_video)

            logger.info("  → %s", out_video)
            output_paths.append(out_video)

        return output_paths

    def unload_models(self) -> None:
        """Free GPU memory."""
        import torch
        del self._wav2lip_model
        del self._face_detector
        self._wav2lip_model = None
        self._face_detector = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("Wav2Lip models unloaded.")
