"""
Digital Avatar Pipeline
========================
Orchestrates all modules end-to-end.

Usage examples
--------------
Voice mode (embed audio + render video)::

    python pipeline.py \\
        --pptx presentation.pptx \\
        --ref-audio reference_voice.wav \\
        --mode voice \\
        --output-dir output/

Video mode (lip-sync avatar in corner + render video)::

    python pipeline.py \\
        --pptx presentation.pptx \\
        --ref-audio reference_voice.wav \\
        --ref-video reference_person.mp4 \\
        --mode video \\
        --output-dir output/

Each module can also be imported and run independently — see the
individual module files.
"""
from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

from config import PipelineConfig, TTSConfig, Wav2LipConfig, VideoCornerConfig
from modules.notes_extractor import extract_slide_texts
from modules.tts_generator import TTSGenerator
from modules.voice_embedder import embed_audio_in_pptx
from modules.video_embedder import embed_videos_in_pptx
from modules.video_builder import build_video_from_slides

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pipeline")


# ── Module runners ────────────────────────────────────────────────────────────

def run_module_1(cfg: PipelineConfig):
    """Module 1: Extract narration texts from the presentation."""
    logger.info("═══ Module 1: Notes Extraction ═══")
    slides = extract_slide_texts(cfg.pptx_path)

    n_with_notes = sum(1 for s in slides if s.has_notes)
    n_body = sum(1 for s in slides if not s.has_notes and not s.is_empty)
    n_empty = sum(1 for s in slides if s.is_empty)

    logger.info(
        "Slides: %d total | %d with notes | %d body text | %d empty",
        len(slides), n_with_notes, n_body, n_empty,
    )
    return slides


def run_module_2(cfg: PipelineConfig, slides, output_dir: Path):
    """Module 2: TTS synthesis with voice cloning."""
    logger.info("═══ Module 2: TTS Generation ═══")
    gen = TTSGenerator(cfg.tts, cfg.reference_audio_path)
    try:
        gen.load_model()
        audio_paths = gen.generate_all(slides, output_dir / "audio_clips")
    finally:
        gen.unload_model()
    return audio_paths


def run_module_3a(cfg: PipelineConfig, slides, audio_paths, output_dir: Path):
    """Module 3a: Voice mode — embed audio in PPTX + render video."""
    logger.info("═══ Module 3a: Voice Embedding ═══")

    out_pptx = output_dir / cfg.output_pptx_name
    embed_audio_in_pptx(cfg.pptx_path, audio_paths, out_pptx)

    logger.info("═══ Module 3a: Video Render ═══")
    out_video = output_dir / cfg.output_video_name
    build_video_from_slides(
        pptx_path=cfg.pptx_path,
        audio_paths=audio_paths,
        output_video=out_video,
        fps=cfg.video_fps,
        sample_rate=cfg.tts.sample_rate,
        render_width=cfg.render_width,
        libreoffice_bin=cfg.libreoffice_bin,
        keep_intermediates=cfg.keep_intermediates,
    )
    return out_pptx, out_video


def run_module_3b(cfg: PipelineConfig, slides, audio_paths, output_dir: Path):
    """Module 3b: Video mode — Wav2Lip lip-sync + embed video in PPTX corner."""
    from modules.wav2lip_runner import Wav2LipRunner

    logger.info("═══ Module 3b: Wav2Lip Synthesis ═══")
    runner = Wav2LipRunner(cfg.wav2lip, wav2lip_repo="wav2lip")
    try:
        runner.load_models()
        video_paths = runner.generate_all(
            audio_paths,
            cfg.reference_video_path,
            output_dir / "avatar_clips",
        )
    finally:
        runner.unload_models()

    logger.info("═══ Module 3b: Video Embedding in PPTX ═══")
    out_pptx = output_dir / cfg.output_pptx_name
    embed_videos_in_pptx(cfg.pptx_path, video_paths, out_pptx, cfg.corner)

    logger.info("═══ Module 3b: Final Video Render ═══")
    out_video = output_dir / cfg.output_video_name
    # For the rendered video we use the plain slide audio (not the corner video)
    build_video_from_slides(
        pptx_path=out_pptx,   # use the PPTX with embedded videos
        audio_paths=audio_paths,
        output_video=out_video,
        fps=cfg.video_fps,
        sample_rate=cfg.tts.sample_rate,
        render_width=cfg.render_width,
        libreoffice_bin=cfg.libreoffice_bin,
        keep_intermediates=cfg.keep_intermediates,
    )
    return out_pptx, out_video


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_pipeline(cfg: PipelineConfig) -> dict:
    """Run the full pipeline according to *cfg*.

    Returns:
        dict with keys ``pptx``, ``video``, ``audio_clips`` (list of Paths).
    """
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Validate inputs
    if not Path(cfg.pptx_path).exists():
        raise FileNotFoundError(f"PPTX not found: {cfg.pptx_path}")
    if not Path(cfg.reference_audio_path).exists():
        raise FileNotFoundError(f"Reference audio not found: {cfg.reference_audio_path}")
    if cfg.mode == "video" and not Path(cfg.reference_video_path).exists():
        raise FileNotFoundError(f"Reference video not found: {cfg.reference_video_path}")

    # ── Module 1 ──────────────────────────────────────────────────────────────
    slides = run_module_1(cfg)

    # ── Module 2 ──────────────────────────────────────────────────────────────
    audio_paths = run_module_2(cfg, slides, output_dir)

    # ── Module 3 ──────────────────────────────────────────────────────────────
    if cfg.mode == "voice":
        out_pptx, out_video = run_module_3a(cfg, slides, audio_paths, output_dir)
    elif cfg.mode == "video":
        out_pptx, out_video = run_module_3b(cfg, slides, audio_paths, output_dir)
    else:
        raise ValueError(f"Unknown mode: {cfg.mode!r}. Choose 'voice' or 'video'.")

    logger.info("═══ Pipeline complete ═══")
    logger.info("  PPTX  → %s", out_pptx)
    logger.info("  Video → %s", out_video)

    return {
        "pptx": out_pptx,
        "video": out_video,
        "audio_clips": audio_paths,
    }


# ── CLI ───────────────────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Digital Avatar Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--pptx", required=True, help="Input .pptx file")
    p.add_argument("--ref-audio", required=True, help="Reference voice audio (WAV/MP3)")
    p.add_argument("--ref-video", default="", help="Reference person video (MP4) [video mode]")
    p.add_argument(
        "--mode", choices=["voice", "video"], default="voice",
        help="Output mode: 'voice' embeds audio, 'video' embeds lip-synced avatar",
    )
    p.add_argument("--output-dir", default="output", help="Output directory")
    p.add_argument("--output-pptx", default="output.pptx", help="Output PPTX filename")
    p.add_argument("--output-video", default="output_video.mp4", help="Output video filename")

    # TTS options
    p.add_argument("--tts-model", default="Qwen/Qwen3-TTS-1.7B")
    p.add_argument("--tts-temperature", type=float, default=0.2)
    p.add_argument("--tts-seed", type=int, default=42)

    # Video corner options
    p.add_argument(
        "--corner-position",
        choices=["top_left", "top_right", "bottom_left", "bottom_right"],
        default="bottom_right",
    )

    # Misc
    p.add_argument("--keep-intermediates", action="store_true")
    p.add_argument("--libreoffice-bin", default="libreoffice")

    # Module-only flags (run just one stage)
    p.add_argument(
        "--only-module", type=int, choices=[1, 2, 3],
        help="Run only the specified module (1=extract, 2=tts, 3=embed). "
             "For debugging / partial runs.",
    )
    return p


def main(argv=None):
    parser = _build_parser()
    args = parser.parse_args(argv)

    cfg = PipelineConfig(
        pptx_path=args.pptx,
        reference_audio_path=args.ref_audio,
        reference_video_path=args.ref_video,
        mode=args.mode,
        output_dir=args.output_dir,
        output_pptx_name=args.output_pptx,
        output_video_name=args.output_video,
        tts=TTSConfig(
            model_name=args.tts_model,
            temperature=args.tts_temperature,
            seed=args.tts_seed,
        ),
        corner=VideoCornerConfig(position=args.corner_position),
        libreoffice_bin=args.libreoffice_bin,
        keep_intermediates=args.keep_intermediates,
    )

    if args.only_module == 1:
        slides = run_module_1(cfg)
        for s in slides:
            src = "notes" if s.has_notes else ("body" if not s.is_empty else "EMPTY")
            print(f"Slide {s.slide_number:>3} [{src}]: {s.text[:100]!r}")
        return

    if args.only_module == 2:
        slides = run_module_1(cfg)
        output_dir = Path(cfg.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        audio_paths = run_module_2(cfg, slides, output_dir)
        for i, p in enumerate(audio_paths):
            print(f"Slide {i+1:>3}: {p}")
        return

    run_pipeline(cfg)


if __name__ == "__main__":
    main()
