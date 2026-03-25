# Lightweight imports always available
from .notes_extractor import extract_slide_texts, SlideText

# Heavy imports are lazy — they pull in torch/transformers only when used
def __getattr__(name):
    if name == "TTSGenerator":
        from .tts_generator import TTSGenerator
        return TTSGenerator
    if name == "embed_audio_in_pptx":
        from .voice_embedder import embed_audio_in_pptx
        return embed_audio_in_pptx
    if name == "embed_videos_in_pptx":
        from .video_embedder import embed_videos_in_pptx
        return embed_videos_in_pptx
    if name == "Wav2LipRunner":
        from .wav2lip_runner import Wav2LipRunner
        return Wav2LipRunner
    if name == "build_video_from_slides":
        from .video_builder import build_video_from_slides
        return build_video_from_slides
    raise AttributeError(f"module 'modules' has no attribute {name!r}")

__all__ = [
    "extract_slide_texts",
    "SlideText",
    "TTSGenerator",
    "embed_audio_in_pptx",
    "embed_videos_in_pptx",
    "Wav2LipRunner",
    "build_video_from_slides",
]
