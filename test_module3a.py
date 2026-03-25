"""
Standalone test for Module 3a — Voice Embedder.

Tests:
  1. embed_audio_in_pptx  — PPTX with embedded audio (opens in PowerPoint/LibreOffice)
  2. build_video_from_slides — MP4 video with slide images + narration audio

Requires: LibreOffice installed (for video render test), ffmpeg, python-pptx.

Usage:
    python test_module3a.py --pptx presentation.pptx --audio-dir /tmp/tts_test
    python test_module3a.py --pptx presentation.pptx --audio-dir /tmp/tts_test --skip-video
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def run_test(pptx: str, audio_dir: str, output_dir: str, skip_video: bool) -> None:
    from modules.notes_extractor import extract_slide_texts
    from modules.voice_embedder import embed_audio_in_pptx
    from modules.video_builder import build_video_from_slides

    audio_dir_path = Path(audio_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Collect audio files (slide_001.wav, slide_002.wav, …)
    slides = extract_slide_texts(pptx)
    audio_paths = []
    for s in slides:
        candidate = audio_dir_path / f"slide_{s.slide_number:03d}.wav"
        audio_paths.append(candidate if candidate.exists() else None)

    print(f"\nFound audio for {sum(1 for p in audio_paths if p)} / {len(audio_paths)} slides\n")

    # Test 1: embed audio in PPTX
    out_pptx = out / "test_voice_output.pptx"
    embed_audio_in_pptx(pptx, audio_paths, out_pptx)
    print(f"✓ PPTX with audio saved: {out_pptx}")

    # Test 2: render video
    if not skip_video:
        out_video = out / "test_voice_video.mp4"
        build_video_from_slides(
            pptx_path=pptx,
            audio_paths=audio_paths,
            output_video=out_video,
            keep_intermediates=False,
        )
        print(f"✓ Video saved: {out_video}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pptx", required=True)
    p.add_argument("--audio-dir", required=True, help="Directory with slide_NNN.wav files")
    p.add_argument("--output-dir", default="/tmp/module3a_test")
    p.add_argument("--skip-video", action="store_true", help="Skip video render (faster test)")
    args = p.parse_args()
    run_test(args.pptx, args.audio_dir, args.output_dir, args.skip_video)


if __name__ == "__main__":
    main()
