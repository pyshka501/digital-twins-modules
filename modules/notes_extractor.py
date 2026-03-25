"""
Module 1 — Notes Extractor
===========================
Parses a PPTX file and returns a list of SlideText objects,
one per slide.

Priority for text:
  1. Speaker notes (notes pane) — primary source
  2. Text shapes on the slide itself — fallback when notes are empty

Future: this module will be extended with an LLM normalization pass
(rephrasing bullets into natural spoken sentences, etc.).  For now
it returns the raw text unchanged.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List

from pptx import Presentation
from pptx.util import Pt


@dataclass
class SlideText:
    """Holds the resolved narration text for one slide."""
    slide_index: int        # 0-based
    slide_number: int       # 1-based (human-facing)
    text: str               # Final text to be narrated
    has_notes: bool         # True if text came from the notes pane
    is_empty: bool          # True if no usable text was found at all


def _clean(text: str) -> str:
    """Strip extra whitespace / newlines while preserving sentence boundaries."""
    # Replace multiple newlines / carriage returns with a single space
    text = re.sub(r"[\r\n]+", " ", text)
    # Collapse multiple spaces
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


def _extract_notes_text(slide) -> str:
    """Return cleaned text from the notes pane, or '' if absent/empty."""
    if not slide.has_notes_slide:
        return ""
    notes_tf = slide.notes_slide.notes_text_frame
    raw = notes_tf.text
    return _clean(raw)


def _extract_slide_body_text(slide) -> str:
    """Return cleaned concatenation of all text shapes on the slide.

    Title shapes are prepended; then body/content shapes follow.
    """
    title_text = ""
    body_parts: list[str] = []

    for shape in slide.shapes:
        if not shape.has_text_frame:
            continue
        # Collect paragraph texts, skipping completely blank paragraphs
        para_texts = [
            _clean(para.text)
            for para in shape.text_frame.paragraphs
            if para.text.strip()
        ]
        if not para_texts:
            continue

        shape_text = " ".join(para_texts)

        # Use the slide's placeholder type to separate title from body
        if hasattr(shape, "placeholder_format") and shape.placeholder_format is not None:
            ph_idx = shape.placeholder_format.idx
            if ph_idx == 0:  # title placeholder
                title_text = shape_text
                continue
        body_parts.append(shape_text)

    parts = ([title_text] if title_text else []) + body_parts
    return " ".join(parts)


def extract_slide_texts(pptx_path: str | Path) -> List[SlideText]:
    """Parse *pptx_path* and return one :class:`SlideText` per slide.

    Args:
        pptx_path: Path to the input .pptx file.

    Returns:
        Ordered list of SlideText objects (index 0 = first slide).
    """
    prs = Presentation(str(pptx_path))
    results: list[SlideText] = []

    for idx, slide in enumerate(prs.slides):
        notes_text = _extract_notes_text(slide)

        if notes_text:
            text = notes_text
            has_notes = True
            is_empty = False
        else:
            body_text = _extract_slide_body_text(slide)
            text = body_text
            has_notes = False
            is_empty = not bool(body_text)

        results.append(
            SlideText(
                slide_index=idx,
                slide_number=idx + 1,
                text=text,
                has_notes=has_notes,
                is_empty=is_empty,
            )
        )

    return results


# ── CLI helper ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys, json

    if len(sys.argv) < 2:
        print("Usage: python -m modules.notes_extractor <file.pptx>")
        sys.exit(1)

    slides = extract_slide_texts(sys.argv[1])
    for s in slides:
        source = "notes" if s.has_notes else ("body" if not s.is_empty else "EMPTY")
        print(f"Slide {s.slide_number:>3} [{source}]: {s.text[:120]!r}")
