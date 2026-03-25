"""
Standalone test for Module 1 — Notes Extractor.

Run with any PPTX file (no GPU required):
    python test_module1.py presentation.pptx

Or without arguments to use a generated synthetic presentation:
    python test_module1.py
"""
from __future__ import annotations

import sys
import textwrap
from pathlib import Path


def _make_test_pptx(path: Path) -> None:
    """Create a small synthetic PPTX for testing purposes."""
    from pptx import Presentation
    from pptx.util import Inches, Pt

    prs = Presentation()
    slide_layout = prs.slide_layouts[1]  # Title and Content

    # Slide 1: has notes
    slide = prs.slides.add_slide(slide_layout)
    slide.shapes.title.text = "Introduction"
    slide.placeholders[1].text = "Welcome to the digital avatar system."
    notes_frame = slide.notes_slide.notes_text_frame
    notes_frame.text = (
        "Hello everyone, welcome to today's presentation. "
        "We will cover the digital avatar pipeline in detail."
    )

    # Slide 2: no notes — should fall back to body text
    slide = prs.slides.add_slide(slide_layout)
    slide.shapes.title.text = "Architecture"
    slide.placeholders[1].text = (
        "Module 1: Notes extraction\n"
        "Module 2: TTS synthesis\n"
        "Module 3: Output generation"
    )

    # Slide 3: has notes
    slide = prs.slides.add_slide(slide_layout)
    slide.shapes.title.text = "Conclusion"
    slide.placeholders[1].text = "Thank you for your attention."
    notes_frame = slide.notes_slide.notes_text_frame
    notes_frame.text = "That concludes the presentation. Are there any questions?"

    # Slide 4: completely empty
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank

    prs.save(str(path))
    print(f"Created test PPTX: {path}")


def run_test(pptx_path: str) -> None:
    from modules.notes_extractor import extract_slide_texts

    slides = extract_slide_texts(pptx_path)

    print(f"\n{'─'*60}")
    print(f"  Module 1 test — {pptx_path}")
    print(f"{'─'*60}")
    print(f"  Total slides: {len(slides)}")
    print()

    for s in slides:
        source = "NOTES" if s.has_notes else ("BODY " if not s.is_empty else "EMPTY")
        text_preview = textwrap.shorten(s.text, width=80, placeholder="…")
        print(f"  Slide {s.slide_number:>3} [{source}]  {text_preview!r}")

    print()
    print("  Summary:")
    print(f"    With notes : {sum(1 for s in slides if s.has_notes)}")
    print(f"    Body text  : {sum(1 for s in slides if not s.has_notes and not s.is_empty)}")
    print(f"    Empty      : {sum(1 for s in slides if s.is_empty)}")
    print(f"{'─'*60}\n")


if __name__ == "__main__":
    if len(sys.argv) >= 2:
        pptx_file = sys.argv[1]
    else:
        pptx_file = "/tmp/test_presentation.pptx"
        _make_test_pptx(Path(pptx_file))

    run_test(pptx_file)
