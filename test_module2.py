"""
Standalone test for Module 2 — TTS Generator.

Requires:
  - A GPU (CUDA) for reasonable speed, though CPU works for testing.
  - A reference audio file (WAV, 3–30 sec, clean speech).
  - transformers >= 4.51 with Qwen3-TTS weights downloaded.

Usage:
    python test_module2.py --ref-audio samples/reference.wav [--texts "Hello." "How are you?"]

The test generates one WAV file per supplied text (or uses built-in defaults)
and prints the output path + duration of each clip.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

DEFAULT_TEXTS = [
    "Welcome everyone. Today we will discuss the digital avatar pipeline.",
    "The first module extracts narration texts from the presentation notes.",
    "In the second stage, we use a voice cloning model to synthesise speech.",
    "The result is a polished video with your voice and avatar embedded in every slide.",
]


def run_test(ref_audio: str, texts: list[str], output_dir: str = "/tmp/tts_test") -> None:
    import soundfile as sf
    from config import TTSConfig
    from modules.tts_generator import TTSGenerator
    from modules.notes_extractor import SlideText

    cfg = TTSConfig(
        temperature=0.2,
        top_p=0.85,
        top_k=20,
        seed=42,
    )

    # Wrap texts in SlideText objects
    slides = [
        SlideText(
            slide_index=i,
            slide_number=i + 1,
            text=t,
            has_notes=True,
            is_empty=False,
        )
        for i, t in enumerate(texts)
    ]

    gen = TTSGenerator(cfg, ref_audio)
    try:
        gen.load_model()
        paths = gen.generate_all(slides, output_dir)
    finally:
        gen.unload_model()

    print(f"\n{'─'*60}")
    print("  Module 2 test results")
    print(f"{'─'*60}")
    for i, p in enumerate(paths):
        if p is None:
            print(f"  Slide {i+1}: SKIPPED (empty)")
        else:
            info = sf.info(str(p))
            print(f"  Slide {i+1}: {p.name}  ({info.duration:.2f}s, {info.samplerate}Hz)")
    print(f"{'─'*60}\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref-audio", required=True, help="Reference voice WAV file")
    p.add_argument("--texts", nargs="*", default=DEFAULT_TEXTS, help="Texts to synthesise")
    p.add_argument("--output-dir", default="/tmp/tts_test")
    args = p.parse_args()
    run_test(args.ref_audio, args.texts, args.output_dir)


if __name__ == "__main__":
    main()
