"""
Pipeline configuration for the digital avatar system.
"""
from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class TTSConfig:
    model_name: str = "Qwen/Qwen3-TTS-1.7B"
    device: str = "cuda"
    # Low temperature is critical for voice consistency across slides
    temperature: float = 0.2
    top_p: float = 0.85
    top_k: int = 20
    seed: int = 42
    sample_rate: int = 24000
    # Silence padding between sentences (seconds)
    sentence_silence: float = 0.3
    # Target RMS for volume normalization (-20 dBFS)
    target_rms_db: float = -20.0


@dataclass
class Wav2LipConfig:
    checkpoint_path: str = "checkpoints/wav2lip.pth"
    face_det_batch_size: int = 16
    wav2lip_batch_size: int = 128
    resize_factor: int = 1
    # Pad bounding box (up, down, left, right)
    pads: Tuple[int, int, int, int] = (0, 10, 0, 0)
    nosmooth: bool = False


@dataclass
class VideoCornerConfig:
    # Corner video size in EMU (English Metric Units); 1 inch = 914400 EMU
    # ~2.5 inch wide, ~1.9 inch tall — typical corner overlay size
    width_emu: int = 2286000   # ~2.5 inch
    height_emu: int = 1714500  # ~1.875 inch
    # Position: "top_left", "top_right", "bottom_left", "bottom_right"
    position: str = "bottom_right"
    margin_emu: int = 228600   # ~0.25 inch from edge


@dataclass
class PipelineConfig:
    # ── Inputs ──────────────────────────────────────────────────
    pptx_path: str = ""
    reference_audio_path: str = ""
    # Required only for video mode
    reference_video_path: str = ""

    # ── Mode ────────────────────────────────────────────────────
    # "voice"  → embed audio in PPTX + render video with slides+audio
    # "video"  → generate lip-sync video per slide, embed in PPTX corner
    mode: str = "voice"

    # ── Output ──────────────────────────────────────────────────
    output_dir: str = "output"
    output_pptx_name: str = "output.pptx"
    output_video_name: str = "output_video.mp4"

    # ── Sub-configs ─────────────────────────────────────────────
    tts: TTSConfig = field(default_factory=TTSConfig)
    wav2lip: Wav2LipConfig = field(default_factory=Wav2LipConfig)
    corner: VideoCornerConfig = field(default_factory=VideoCornerConfig)

    # ── Misc ────────────────────────────────────────────────────
    # Slide render resolution for the output video (width x height)
    render_width: int = 1920
    render_height: int = 1080
    video_fps: int = 25
    # LibreOffice executable (used to render slides to PNG on Linux)
    libreoffice_bin: str = "libreoffice"
    # Keep intermediate files (audio clips, frame images, etc.)
    keep_intermediates: bool = False
