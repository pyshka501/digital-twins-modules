"""
Module 2 — TTS Generator (Qwen3-TTS 1.7B)
==========================================
Clones a speaker voice from a reference audio clip and synthesises
speech for every slide text.

Voice-consistency strategy
--------------------------
The single biggest challenge is that TTS models tend to "drift" across
independent calls — pitch, pace and accent shift subtly between slides.
We address this with three complementary techniques:

1. **Single speaker embedding** — the reference audio is encoded *once*;
   the resulting embedding is reused for all slides, so every call gets
   the same speaker identity vector.

2. **Low stochasticity** — temperature=0.2, top_p=0.85, top_k=20 greatly
   reduce sampling variance without making speech robotic.

3. **RMS normalisation** — after generation each clip is volume-normalised
   to a fixed target level so loudness differences don't make slides sound
   like different people.

Qwen3-TTS interface
-------------------
The model is accessed via the `transformers` AutoModel API.
Minimum requirements:
  pip install transformers>=4.51 soundfile torch torchaudio

Model weights: https://huggingface.co/Qwen/Qwen3-TTS-1.7B
"""
from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import soundfile as sf

from config import TTSConfig
from modules.notes_extractor import SlideText

logger = logging.getLogger(__name__)


# ── Audio utilities ──────────────────────────────────────────────────────────

def _load_audio_mono(path: str | Path, target_sr: int) -> np.ndarray:
    """Load audio, convert to mono float32, resample if needed."""
    import torchaudio

    wav, sr = torchaudio.load(str(path))
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)
        wav = resampler(wav)
    return wav.squeeze(0).numpy()


def _rms_normalise(audio: np.ndarray, target_db: float = -20.0) -> np.ndarray:
    """Normalise audio to *target_db* RMS level (dBFS)."""
    rms = np.sqrt(np.mean(audio ** 2))
    if rms < 1e-9:
        return audio  # silence — don't touch
    target_rms = 10 ** (target_db / 20.0)
    return audio * (target_rms / rms)


def _add_silence(audio: np.ndarray, duration_s: float, sr: int) -> np.ndarray:
    """Append *duration_s* seconds of silence."""
    silence = np.zeros(int(duration_s * sr), dtype=audio.dtype)
    return np.concatenate([audio, silence])


# ── Model wrapper ────────────────────────────────────────────────────────────

class TTSGenerator:
    """Wraps Qwen3-TTS-1.7B with consistent voice cloning across slides.

    Usage::

        gen = TTSGenerator(cfg, reference_audio_path="ref.wav")
        gen.load_model()
        audio_paths = gen.generate_all(slides, output_dir="audio_clips")
    """

    def __init__(self, cfg: TTSConfig, reference_audio_path: str | Path):
        self.cfg = cfg
        self.ref_audio_path = Path(reference_audio_path)
        self._model = None
        self._tokenizer = None
        self._speaker_embedding: Optional[torch.Tensor] = None

    # ── Lifecycle ────────────────────────────────────────────────────────────

    def load_model(self) -> None:
        """Load the model onto the configured device.  Call once before generation."""
        from transformers import AutoTokenizer, AutoModelForSpeechSeq2Seq

        logger.info("Loading Qwen3-TTS model: %s", self.cfg.model_name)
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.cfg.model_name, trust_remote_code=True
        )
        self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.cfg.model_name,
            torch_dtype=torch.float16 if self.cfg.device == "cuda" else torch.float32,
            trust_remote_code=True,
        ).to(self.cfg.device)
        self._model.eval()
        logger.info("Model loaded.")

        # Pre-compute speaker embedding once
        self._precompute_speaker_embedding()

    def _precompute_speaker_embedding(self) -> None:
        """Encode the reference audio into a speaker embedding tensor.

        By computing this once and reusing it for every slide we guarantee
        every synthesis call receives exactly the same speaker identity,
        which is the main lever for cross-slide voice consistency.
        """
        logger.info("Computing speaker embedding from: %s", self.ref_audio_path)
        ref_wav = _load_audio_mono(self.ref_audio_path, self.cfg.sample_rate)
        ref_tensor = torch.from_numpy(ref_wav).unsqueeze(0).to(self.cfg.device)

        with torch.no_grad():
            # Qwen3-TTS exposes get_speaker_embedding (or equivalent).
            # If the model version uses a different method name, adjust here.
            if hasattr(self._model, "get_speaker_embedding"):
                self._speaker_embedding = self._model.get_speaker_embedding(ref_tensor)
            else:
                # Fallback: keep raw waveform tensor; pass as reference_speech
                self._speaker_embedding = ref_tensor

        logger.info("Speaker embedding ready.")

    # ── Synthesis ────────────────────────────────────────────────────────────

    def _set_seed(self, seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _synthesise_one(self, text: str, slide_idx: int) -> np.ndarray:
        """Synthesise *text* and return a float32 numpy audio array."""
        # Use a per-slide deterministic seed derived from the global seed.
        # This makes re-runs reproducible while still giving each slide its
        # own independent random state (no bleed-over between slides).
        self._set_seed(self.cfg.seed + slide_idx * 31337)

        inputs = self._tokenizer(text, return_tensors="pt").to(self.cfg.device)

        gen_kwargs = dict(
            temperature=self.cfg.temperature,
            top_p=self.cfg.top_p,
            top_k=self.cfg.top_k,
            do_sample=True,
        )

        # Pass speaker embedding / reference audio depending on model API
        if hasattr(self._model, "generate_speech"):
            # CosyVoice-style API
            with torch.no_grad():
                audio_tensor = self._model.generate_speech(
                    **inputs,
                    speaker_embedding=self._speaker_embedding,
                    **gen_kwargs,
                )
        else:
            # Generic seq2seq generate; the model returns a waveform in logits
            with torch.no_grad():
                output = self._model.generate(
                    **inputs,
                    forced_decoder_ids=None,
                    reference_speech=self._speaker_embedding,
                    **gen_kwargs,
                )
            audio_tensor = output

        audio_np = audio_tensor.squeeze().float().cpu().numpy()
        return audio_np

    # ── Public API ───────────────────────────────────────────────────────────

    def generate_all(
        self,
        slides: List[SlideText],
        output_dir: str | Path,
    ) -> List[Optional[Path]]:
        """Synthesise audio for every slide, save as WAV files.

        Args:
            slides: Output of :func:`extract_slide_texts`.
            output_dir: Directory where individual WAV files are saved.

        Returns:
            List of Path objects (one per slide).  ``None`` if a slide
            was empty (no text to speak).
        """
        if self._model is None:
            raise RuntimeError("Call load_model() before generate_all().")

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        paths: list[Optional[Path]] = []

        for slide in slides:
            if slide.is_empty or not slide.text.strip():
                logger.info("Slide %d: empty — skipping TTS.", slide.slide_number)
                paths.append(None)
                continue

            logger.info(
                "Slide %d/%d: synthesising %d chars...",
                slide.slide_number, len(slides), len(slide.text),
            )

            try:
                audio = self._synthesise_one(slide.text, slide.slide_index)
                # Post-process: normalise volume
                audio = _rms_normalise(audio, self.cfg.target_rms_db)
                # Add a short trailing silence so slides don't sound clipped
                audio = _add_silence(audio, self.cfg.sentence_silence, self.cfg.sample_rate)

                out_path = out_dir / f"slide_{slide.slide_number:03d}.wav"
                sf.write(str(out_path), audio, self.cfg.sample_rate)
                logger.info("  → saved %s", out_path)
                paths.append(out_path)

            except Exception as exc:
                logger.error("Slide %d TTS failed: %s", slide.slide_number, exc)
                paths.append(None)

        return paths

    def unload_model(self) -> None:
        """Free GPU memory."""
        del self._model
        del self._tokenizer
        del self._speaker_embedding
        self._model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("TTS model unloaded.")
