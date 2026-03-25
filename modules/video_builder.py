"""
Module — Video Builder
======================
Renders a PPTX presentation to a video file with narration audio.

Two render backends
-------------------
* **LibreOffice** (default on Linux):
  Converts each slide to a PNG via ``libreoffice --headless``, then
  builds a video with ``ffmpeg``.

* **Fallback** (python-pptx + Pillow):
  Renders shape backgrounds and text.  Quality is lower but requires no
  external tools.

The audio track is assembled by concatenating the per-slide WAV clips with
the correct duration for each slide image (audio duration controls timing).
If a slide has no audio, a configurable minimum display time is used.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)

# Minimum time a silent slide is shown (seconds)
_DEFAULT_SILENT_SLIDE_DURATION = 3.0


# ── PPTX → PNG via LibreOffice ───────────────────────────────────────────────

def _render_slides_libreoffice(
    pptx_path: Path,
    out_dir: Path,
    libreoffice_bin: str = "libreoffice",
    target_width: int = 1920,
) -> List[Path]:
    """Export every slide as a PNG using LibreOffice headless.

    LibreOffice names the output files as  <stem>_<N>.png  (1-indexed).
    We rename them to zero-padded names for easy sorting.

    Returns list of PNG paths in slide order.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        libreoffice_bin,
        "--headless",
        "--convert-to", "png",
        "--outdir", str(out_dir),
        str(pptx_path),
    ]
    logger.info("Rendering slides with LibreOffice…")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"LibreOffice failed:\n{result.stderr}\n{result.stdout}"
        )

    # LibreOffice outputs <stem>.png for single-slide or <stem>N.png / <stem>-N.png
    # Collect and sort them
    stem = pptx_path.stem
    pngs = sorted(
        out_dir.glob(f"{stem}*.png"),
        key=lambda p: p.name,
    )

    if not pngs:
        raise RuntimeError(
            f"LibreOffice produced no PNG files in {out_dir}. "
            "Make sure the file is a valid PPTX and LibreOffice is installed."
        )

    # Optionally resize to target_width (maintain aspect ratio)
    for png in pngs:
        _resize_png_if_needed(png, target_width)

    return pngs


def _resize_png_if_needed(png_path: Path, target_width: int) -> None:
    """Resize PNG to *target_width* if it's wider, using ffmpeg (fast)."""
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height",
         "-of", "csv=p=0", str(png_path)],
        capture_output=True, text=True,
    )
    if probe.returncode != 0:
        return
    try:
        w, h = (int(x) for x in probe.stdout.strip().split(","))
    except ValueError:
        return

    if w <= target_width:
        return

    tmp = png_path.with_suffix(".tmp.png")
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(png_path),
         "-vf", f"scale={target_width}:-2",
         str(tmp)],
        check=True, capture_output=True,
    )
    tmp.replace(png_path)


# ── Audio assembly ────────────────────────────────────────────────────────────

def _get_audio_duration(audio_path: Path) -> float:
    """Return audio duration via soundfile (no subprocess)."""
    info = sf.info(str(audio_path))
    return info.duration


def _build_concat_audio(
    audio_paths: List[Optional[Path]],
    sample_rate: int,
    silent_duration: float,
) -> np.ndarray:
    """Concatenate per-slide audio clips into one continuous waveform.

    Silent slides receive a sine-free silence block of *silent_duration* seconds.
    """
    chunks: list[np.ndarray] = []
    for ap in audio_paths:
        if ap is not None and ap.exists():
            data, sr = sf.read(str(ap), dtype="float32")
            if data.ndim > 1:
                data = data.mean(axis=1)
            if sr != sample_rate:
                import torchaudio, torch
                t = torch.from_numpy(data).unsqueeze(0)
                t = torchaudio.functional.resample(t, sr, sample_rate)
                data = t.squeeze(0).numpy()
            chunks.append(data)
        else:
            silence = np.zeros(int(silent_duration * sample_rate), dtype=np.float32)
            chunks.append(silence)
    return np.concatenate(chunks)


def _slide_durations(
    audio_paths: List[Optional[Path]],
    silent_duration: float,
) -> List[float]:
    """Return display duration (seconds) for each slide."""
    durations = []
    for ap in audio_paths:
        if ap is not None and ap.exists():
            durations.append(_get_audio_duration(ap))
        else:
            durations.append(silent_duration)
    return durations


# ── FFmpeg video assembly ─────────────────────────────────────────────────────

def _build_video_ffmpeg(
    slide_pngs: List[Path],
    audio_paths: List[Optional[Path]],
    output_path: Path,
    fps: int,
    sample_rate: int,
    silent_duration: float,
    tmp_dir: Path,
) -> None:
    """Assemble a video from slide PNGs + per-slide audio using ffmpeg."""

    durations = _slide_durations(audio_paths, silent_duration)

    # Write the full audio track
    full_audio = _build_concat_audio(audio_paths, sample_rate, silent_duration)
    audio_out = tmp_dir / "full_audio.wav"
    sf.write(str(audio_out), full_audio, sample_rate)

    # Build an ffmpeg concat demuxer file for the images
    concat_file = tmp_dir / "slides.txt"
    with open(concat_file, "w") as f:
        for png, dur in zip(slide_pngs, durations):
            f.write(f"file '{png.resolve()}'\n")
            f.write(f"duration {dur:.6f}\n")
        # ffmpeg concat demuxer needs a final "file" line
        f.write(f"file '{slide_pngs[-1].resolve()}'\n")

    cmd = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0", "-i", str(concat_file),
        "-i", str(audio_out),
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        str(output_path),
    ]
    logger.info("Building video with ffmpeg…")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{result.stderr}")


# ── Public API ────────────────────────────────────────────────────────────────

def build_video_from_slides(
    pptx_path: str | Path,
    audio_paths: List[Optional[Path]],
    output_video: str | Path,
    fps: int = 25,
    sample_rate: int = 24000,
    render_width: int = 1920,
    libreoffice_bin: str = "libreoffice",
    silent_slide_duration: float = _DEFAULT_SILENT_SLIDE_DURATION,
    keep_intermediates: bool = False,
) -> Path:
    """Render a narrated video from a PPTX and per-slide audio clips.

    Args:
        pptx_path:            Input presentation.
        audio_paths:          Per-slide audio WAV paths (None for silent slides).
        output_video:         Output MP4 path.
        fps:                  Video frame rate.
        sample_rate:          Audio sample rate.
        render_width:         Width of rendered slide images.
        libreoffice_bin:      Path/name of the LibreOffice binary.
        silent_slide_duration: How long to show slides without audio.
        keep_intermediates:   If True, keep temp PNG/WAV files.

    Returns:
        Path to the created video file.
    """
    pptx_path = Path(pptx_path)
    output_video = Path(output_video)
    output_video.parent.mkdir(parents=True, exist_ok=True)

    tmp_dir = output_video.parent / "_tmp_video_build"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        slide_pngs = _render_slides_libreoffice(
            pptx_path, tmp_dir / "slides",
            libreoffice_bin=libreoffice_bin,
            target_width=render_width,
        )

        if len(slide_pngs) != len(audio_paths):
            logger.warning(
                "Slide count mismatch: %d PNGs vs %d audio paths. "
                "Padding with None.",
                len(slide_pngs), len(audio_paths),
            )
            diff = len(slide_pngs) - len(audio_paths)
            if diff > 0:
                audio_paths = list(audio_paths) + [None] * diff
            else:
                audio_paths = list(audio_paths)[:len(slide_pngs)]

        _build_video_ffmpeg(
            slide_pngs=slide_pngs,
            audio_paths=audio_paths,
            output_path=output_video,
            fps=fps,
            sample_rate=sample_rate,
            silent_duration=silent_slide_duration,
            tmp_dir=tmp_dir,
        )

    finally:
        if not keep_intermediates and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    logger.info("Video saved: %s", output_video)
    return output_video
