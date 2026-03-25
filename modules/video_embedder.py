"""
Module 3b helper — Video Embedder
===================================
Embeds avatar video clips into the corner of each slide in a PPTX file.

Each video:
* Is placed in a configurable corner (default: bottom-right).
* Has autoplay enabled via OOXML timing elements.
* Is embedded as a direct media part (self-contained PPTX).

OOXML video embedding requires:
  - A <p:pic> shape with <p:nvPr><p:videoFile .../></p:nvPr>
  - A <p:timing> block that triggers play on slide entry.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional
from lxml import etree

from pptx import Presentation
from pptx.util import Emu

logger = logging.getLogger(__name__)

_NSMAP = {
    "a":   "http://schemas.openxmlformats.org/drawingml/2006/main",
    "p":   "http://schemas.openxmlformats.org/presentationml/2006/main",
    "r":   "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}


def _corner_position(
    slide_width: int,
    slide_height: int,
    vid_w: int,
    vid_h: int,
    margin: int,
    position: str,
) -> tuple[int, int]:
    """Return (x, y) top-left corner of the video shape in EMU."""
    if position == "top_left":
        return margin, margin
    elif position == "top_right":
        return slide_width - vid_w - margin, margin
    elif position == "bottom_left":
        return margin, slide_height - vid_h - margin
    else:  # bottom_right (default)
        return slide_width - vid_w - margin, slide_height - vid_h - margin


def _embed_video_shape(slide, video_path: Path, x: int, y: int, cx: int, cy: int) -> str:
    """Add a video shape to *slide* at the given position/size.

    Returns the shape id string (needed for timing XML).
    """
    slide_part = slide.part

    # Media relationship (video)
    video_rId = slide_part.relate_to(
        str(video_path),
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships/video",
        is_external=False,
    )
    # Additional "media" rel for Office 2013+
    try:
        slide_part.relate_to(
            str(video_path),
            "http://schemas.microsoft.com/office/2007/relationships/media",
            is_external=False,
        )
    except Exception:
        pass

    shape_id = "8001"

    pic_xml = f"""
<p:pic xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
       xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
       xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <p:nvPicPr>
    <p:cNvPr id="{shape_id}" name="AvatarVideo" descr="avatar">
      <a:hlinkClick r:id="" action="ppaction://media"/>
    </p:cNvPr>
    <p:cNvPicPr>
      <a:picLocks noChangeAspect="1"/>
    </p:cNvPicPr>
    <p:nvPr>
      <p:videoFile r:link="{video_rId}"/>
    </p:nvPr>
  </p:nvPicPr>
  <p:blipFill>
    <a:blip r:embed="{video_rId}"/>
    <a:stretch><a:fillRect/></a:stretch>
  </p:blipFill>
  <p:spPr>
    <a:xfrm>
      <a:off x="{x}" y="{y}"/>
      <a:ext cx="{cx}" cy="{cy}"/>
    </a:xfrm>
    <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
  </p:spPr>
</p:pic>"""

    pic_el = etree.fromstring(pic_xml)
    slide.shapes._spTree.append(pic_el)

    # Insert autoplay timing
    _add_video_autoplay_timing(slide, shape_id)

    return shape_id


def _add_video_autoplay_timing(slide, shape_id: str) -> None:
    """Add timing XML to autoplay the video on slide entry."""
    slide_xml = slide._element
    p_ns = "http://schemas.openxmlformats.org/presentationml/2006/main"

    timing_tag = f"{{{p_ns}}}timing"
    timing_el = slide_xml.find(timing_tag)
    if timing_el is None:
        timing_el = etree.SubElement(slide_xml, timing_tag)

    tn_lst_tag = f"{{{p_ns}}}tnLst"
    tn_lst = timing_el.find(tn_lst_tag)
    if tn_lst is None:
        tn_lst = etree.SubElement(timing_el, tn_lst_tag)

    timing_xml = f"""
<p:par xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
       xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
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
                        <p:spTgt spid="{shape_id}"/>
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

    timing_el_entry = etree.fromstring(timing_xml)
    tn_lst.append(timing_el_entry)


def embed_videos_in_pptx(
    src_pptx: str | Path,
    video_paths: List[Optional[Path]],
    output_pptx: str | Path,
    corner_cfg,
) -> Path:
    """Embed avatar videos into slide corners.

    Args:
        src_pptx:    Source presentation.
        video_paths: Per-slide video paths (None → skip).
        output_pptx: Output path.
        corner_cfg:  :class:`~config.VideoCornerConfig` instance.

    Returns:
        Path to the saved PPTX.
    """
    prs = Presentation(str(src_pptx))
    output_pptx = Path(output_pptx)
    output_pptx.parent.mkdir(parents=True, exist_ok=True)

    slide_w = prs.slide_width
    slide_h = prs.slide_height

    if len(video_paths) != len(prs.slides):
        raise ValueError(
            f"video_paths length ({len(video_paths)}) != slides ({len(prs.slides)})"
        )

    for slide_idx, (slide, video_path) in enumerate(zip(prs.slides, video_paths)):
        if video_path is None:
            continue
        if not video_path.exists():
            logger.warning("Slide %d: video not found: %s", slide_idx + 1, video_path)
            continue

        cx = corner_cfg.width_emu
        cy = corner_cfg.height_emu
        x, y = _corner_position(
            slide_w, slide_h, cx, cy,
            corner_cfg.margin_emu, corner_cfg.position,
        )

        logger.info(
            "Slide %d: embedding video %s at (%d, %d)",
            slide_idx + 1, video_path.name, x, y,
        )
        _embed_video_shape(slide, video_path, x, y, cx, cy)

    prs.save(str(output_pptx))
    logger.info("Saved PPTX with videos: %s", output_pptx)
    return output_pptx
