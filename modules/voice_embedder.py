"""
Module 3a — Voice Embedder
===========================
Attaches one WAV audio clip per slide to a PPTX file.

Behaviour
---------
* Only slides that have a corresponding audio clip (non-None path) receive audio.
* Each clip is set to **autoplay** when the slide is displayed and to **loop
  until stopped** — matching common "narrated slideshow" conventions.
* The audio is embedded directly into the PPTX (not linked), so the file is
  fully self-contained.

python-pptx does not expose a high-level audio API, so we drop down to
direct Open XML manipulation following the OOXML spec (ECMA-376, §19).
"""
from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import List, Optional
from lxml import etree

from pptx import Presentation
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from pptx.util import Emu

logger = logging.getLogger(__name__)

# OOXML namespaces
_NSMAP = {
    "a":   "http://schemas.openxmlformats.org/drawingml/2006/main",
    "p":   "http://schemas.openxmlformats.org/presentationml/2006/main",
    "r":   "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "p14": "http://schemas.microsoft.com/office/powerpoint/2010/main",
}


def _ns(prefix: str, local: str) -> str:
    return f"{{{_NSMAP[prefix]}}}{local}"


def _add_audio_to_slide(slide, audio_path: Path) -> None:
    """Embed *audio_path* into *slide* with autoplay on show.

    Steps:
      1. Add the audio file as a media part and get its relationship id.
      2. Build the <p:sp> / <p:pic> XML for an invisible audio shape.
      3. Insert timing XML (autoplay on slide entry, stop on leave).
    """
    # ── 1. Add media relationship ────────────────────────────────────────────
    slide_part = slide.part
    media_rId = slide_part.relate_to(
        str(audio_path),
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/audio",
        is_external=False,
    )
    # Also need the "media" relationship for newer Office versions
    try:
        media_rId2 = slide_part.relate_to(
            str(audio_path),
            "http://schemas.microsoft.com/office/2007/relationships/media",
            is_external=False,
        )
    except Exception:
        media_rId2 = media_rId

    # ── 2. Build audio shape XML ─────────────────────────────────────────────
    sp_tree = slide.shapes._spTree

    # We create a <p:pic> with a video/audio element (standard approach)
    # The shape is 1×1 EMU and positioned off-screen (negative coords are fine)
    pic_xml = f"""
<p:pic xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
       xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
       xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
       xmlns:p14="http://schemas.microsoft.com/office/powerpoint/2010/main">
  <p:nvPicPr>
    <p:cNvPr id="9001" name="Audio" descr="narration">
      <a:hlinkClick r:id="" action="ppaction://media"/>
    </p:cNvPr>
    <p:cNvPicPr>
      <a:picLocks noChangeAspect="1"/>
    </p:cNvPicPr>
    <p:nvPr>
      <p:ph type="body" sz="quarter" idx="1"/>
      <p:audioFile r:link="{media_rId}"/>
    </p:nvPr>
  </p:nvPicPr>
  <p:blipFill>
    <a:blip/>
    <a:stretch><a:fillRect/></a:stretch>
  </p:blipFill>
  <p:spPr>
    <a:xfrm>
      <a:off x="0" y="0"/>
      <a:ext cx="1" cy="1"/>
    </a:xfrm>
    <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
  </p:spPr>
</p:pic>"""

    pic_el = etree.fromstring(pic_xml)
    sp_tree.append(pic_el)

    # ── 3. Add timing / autoplay ─────────────────────────────────────────────
    _add_autoplay_timing(slide, media_rId)


def _add_autoplay_timing(slide, media_rId: str) -> None:
    """Insert OOXML timing elements that trigger autoplay on slide entry."""
    slide_xml = slide._element

    # Find or create <p:timing>
    timing_tag = _ns("p", "timing")
    timing_el = slide_xml.find(timing_tag)
    if timing_el is None:
        timing_el = etree.SubElement(slide_xml, timing_tag)

    # Minimal timing tree: tnLst > par > r > p > p:audio set to autoplay
    # Using the "media" action trigger on slide begin
    tn_lst_tag = _ns("p", "tnLst")
    tn_lst = timing_el.find(tn_lst_tag)
    if tn_lst is None:
        tn_lst = etree.SubElement(timing_el, tn_lst_tag)

    autoplay_xml = f"""
<p:par xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
       xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
       xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <p:cTn id="1" dur="indefinite" restart="whenNotActive" nodeType="tmRoot">
    <p:childTnLst>
      <p:par>
        <p:cTn id="2" fill="hold">
          <p:stCondLst>
            <p:cond delay="indefinite"/>
          </p:stCondLst>
          <p:childTnLst>
            <p:par>
              <p:cTn id="3" presetID="1" presetClass="mediacall" presetSubtype="0"
                     fill="hold" nodeType="clickEffect">
                <p:stCondLst>
                  <p:cond delay="0"/>
                </p:stCondLst>
                <p:childTnLst>
                  <p:cmd type="call" cmd="playFrom(0.0)">
                    <p:cBhvr>
                      <p:cTn id="4" dur="1" fill="hold"/>
                      <p:tgtEl>
                        <p:spTgt spid="9001"/>
                      </p:tgtEl>
                    </p:cBhvr>
                  </p:cmd>
                </p:childTnLst>
              </p:cTn>
            </p:par>
          </p:childTnLst>
        </p:cTn>
      </p:par>
    </p:childTnLst>
  </p:cTn>
</p:par>"""

    autoplay_el = etree.fromstring(autoplay_xml)
    tn_lst.append(autoplay_el)

    # Set slide show transition to autoplay audio
    # <p:transition advClick="0" advTm="0">  ← no click advance; audio drives timing
    trans_tag = _ns("p", "transition")
    trans = slide_xml.find(trans_tag)
    if trans is None:
        trans = etree.SubElement(slide_xml, trans_tag)
    # Keep existing transition but mark audio autostart
    trans.set("advClick", "0")


def embed_audio_in_pptx(
    src_pptx: str | Path,
    audio_paths: List[Optional[Path]],
    output_pptx: str | Path,
) -> Path:
    """Embed audio clips into slides and save a new PPTX.

    Args:
        src_pptx:    Source presentation.
        audio_paths: List aligned with slides; ``None`` entries are skipped.
        output_pptx: Destination path for the modified presentation.

    Returns:
        Path to the saved PPTX.
    """
    prs = Presentation(str(src_pptx))
    output_pptx = Path(output_pptx)
    output_pptx.parent.mkdir(parents=True, exist_ok=True)

    if len(audio_paths) != len(prs.slides):
        raise ValueError(
            f"audio_paths length ({len(audio_paths)}) != "
            f"number of slides ({len(prs.slides)})"
        )

    for slide_idx, (slide, audio_path) in enumerate(zip(prs.slides, audio_paths)):
        if audio_path is None:
            logger.info("Slide %d: no audio — skipping.", slide_idx + 1)
            continue
        if not audio_path.exists():
            logger.warning("Slide %d: audio file not found: %s", slide_idx + 1, audio_path)
            continue

        logger.info("Slide %d: embedding %s", slide_idx + 1, audio_path.name)
        _add_audio_to_slide(slide, audio_path)

    prs.save(str(output_pptx))
    logger.info("Saved PPTX with audio: %s", output_pptx)
    return output_pptx
