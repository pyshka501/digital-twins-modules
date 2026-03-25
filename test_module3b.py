"""
Standalone test for Module 3b — Wav2Lip Runner + Video Embedder.

Tests:
  1. Wav2LipRunner.generate_all — generates lip-synced video per slide
  2. embed_videos_in_pptx      — embeds videos in PPTX slide corners
  3. build_video_from_slides   — renders final video

Requires:
  - Wav2Lip repo cloned to wav2lip/ and checkpoint at checkpoints/wav2lip.pth
  - CUDA GPU (V100 recommended)
  - LibreOffice + ffmpeg for video render

Usage:
    python test_module3b.py \\
        --pptx presentation.pptx \\
        --ref-video person.mp4 \\
        --audio-dir /tmp/tts_test
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def run_test(
    pptx: str,
    ref_video: str,
    audio_dir: str,
    output_dir: str,
    checkpoint: str,
    skip_video: bool,
) -> None:
    from config import Wav2LipConfig, VideoCornerConfig
    from modules.notes_extractor import extract_slide_texts
    from modules.wav2lip_runner import Wav2LipRunner
    from modules.video_embedder import embed_videos_in_pptx
    from modules.video_builder import build_video_from_slides

    audio_dir_path = Path(audio_dir)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    slides = extract_slide_texts(pptx)
    audio_paths = []
    for s in slides:
        candidate = audio_dir_path / f"slide_{s.slide_number:03d}.wav"
        audio_paths.append(candidate if candidate.exists() else None)

    print(f"\nFound audio for {sum(1 for p in audio_paths if p)} / {len(audio_paths)} slides\n")

    # Wav2Lip
    wav2lip_cfg = Wav2LipConfig(checkpoint_path=checkpoint)
    runner = Wav2LipRunner(wav2lip_cfg, wav2lip_repo="wav2lip")
    try:
        runner.load_models()
        video_paths = runner.generate_all(audio_paths, ref_video, out / "avatar_clips")
    finally:
        runner.unload_models()

    print(f"\nGenerated videos:")
    for i, p in enumerate(video_paths):
        print(f"  Slide {i+1}: {p}")

    # Embed in PPTX
    corner_cfg = VideoCornerConfig(position="bottom_right")
    out_pptx = out / "test_video_output.pptx"
    embed_videos_in_pptx(pptx, video_paths, out_pptx, corner_cfg)
    print(f"\n✓ PPTX with videos saved: {out_pptx}")

    # Render final video
    if not skip_video:
        out_video = out / "test_video_final.mp4"
        build_video_from_slides(
            pptx_path=out_pptx,
            audio_paths=audio_paths,
            output_video=out_video,
            keep_intermediates=False,
        )
        print(f"✓ Final video saved: {out_video}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pptx", required=True)
    p.add_argument("--ref-video", required=True, help="Reference person MP4")
    p.add_argument("--audio-dir", required=True, help="Directory with slide_NNN.wav files")
    p.add_argument("--output-dir", default="/tmp/module3b_test")
    p.add_argument("--checkpoint", default="checkpoints/wav2lip.pth")
    p.add_argument("--skip-video", action="store_true")
    args = p.parse_args()
    run_test(
        args.pptx, args.ref_video, args.audio_dir,
        args.output_dir, args.checkpoint, args.skip_video,
    )


if __name__ == "__main__":
    main()
