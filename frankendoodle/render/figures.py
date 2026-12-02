"""SVG figures the note writer redraws from the board: validation, loading and PDF export."""

from __future__ import annotations

import io
import logging
from pathlib import Path

from lxml import etree
from reportlab.graphics import renderPDF
from reportlab.graphics.shapes import Drawing
from svglib.svglib import svg2rlg

from .fonts import SVG_SANS, register_svg_fonts

log = logging.getLogger("frankenDoodle.figures")

SVG_NAMESPACE = "http://www.w3.org/2000/svg"
_STRICT_PARSER = etree.XMLParser(resolve_entities=False, no_network=True)


def _parse_svg_root(svg_path: Path) -> etree._Element:
    """Strictly parsed `<svg>` root; raises ValueError with a short reason otherwise."""
    if not svg_path.is_file():
        raise ValueError(f"{svg_path.name}: file not found")
    try:
        root = etree.parse(str(svg_path), _STRICT_PARSER).getroot()
    except etree.XMLSyntaxError as exc:
        raise ValueError(f"{svg_path.name}: broken XML ({exc})") from exc
    if root.tag != f"{{{SVG_NAMESPACE}}}svg":
        raise ValueError(f'{svg_path.name}: root element must be <svg xmlns="{SVG_NAMESPACE}">')
    return root


def svg_problem(svg_path: Path) -> str | None:
    """Why the file is not a usable SVG figure, or None when it is fine."""
    try:
        _parse_svg_root(svg_path)
    except ValueError as exc:
        return str(exc)
    return None


def load_figure(svg_path: Path) -> Drawing | None:
    """ReportLab drawing of an SVG figure, with DejaVu as the default font; None if unusable."""
    try:
        root = _parse_svg_root(svg_path)
    except ValueError as exc:
        log.warning("рисунок пропущен: %s", exc)
        return None

    register_svg_fonts()
    # without a font-family svglib falls back to Helvetica, which has no Cyrillic
    if root.get("font-family") is None:
        root.set("font-family", SVG_SANS)
    svg_bytes = etree.tostring(root)
    drawing = svg2rlg(io.BytesIO(svg_bytes), external_reference_root=str(svg_path.parent))
    if drawing is None or drawing.width <= 0 or drawing.height <= 0:
        log.warning("рисунок пропущен: %s: svglib could not draw it", svg_path.name)
        return None
    return drawing


def figure_to_pdf(svg_path: Path, pdf_path: Path) -> bool:
    """Write the SVG figure as a vector PDF for \\includegraphics; False if it is unusable."""
    drawing = load_figure(svg_path)
    if drawing is None:
        return False
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    renderPDF.drawToFile(drawing, str(pdf_path))
    return True
