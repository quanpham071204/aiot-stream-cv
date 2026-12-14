"""Drawing helpers of make_slides.py: theme, layouts and the few building blocks every slide uses."""
import copy
import io
import re
from pathlib import Path

import cv2
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.dml import MSO_THEME_COLOR as T
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.shapes.autoshape import Shape
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "docs/report/figures"
THEME = {"dk1": "1F2D33", "lt1": "FFFFFF", "dk2": "0C2D3E", "lt2": "E4F1F2", "accent1": "0E7C86", "accent2": "C2570C",
         "accent3": "B3261E", "accent4": "4F6570", "accent5": "7FB9BE", "accent6": "F6C9A0"}
INK, WHITE, DARK, PALE = T.TEXT_1, T.BACKGROUND_1, T.TEXT_2, T.BACKGROUND_2
TEAL, ORANGE, RED, GREY, SKY, SAND = T.ACCENT_1, T.ACCENT_2, T.ACCENT_3, T.ACCENT_4, T.ACCENT_5, T.ACCENT_6
LEFT, CENTER, TOP, MIDDLE = PP_ALIGN.LEFT, PP_ALIGN.CENTER, MSO_ANCHOR.TOP, MSO_ANCHOR.MIDDLE
B = {"bold": True, "color": TEAL}

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)


def _place(shape, x, y, w, h):
    shape.left, shape.top, shape.width, shape.height = (Inches(v) for v in (x, y, w, h))


def _kind(placeholder):
    return placeholder.placeholder_format.type.name


def _setup():
    part = next(r.target_part for r in prs.slide_master.part.rels.values() if r.reltype.endswith("/theme"))
    xml = part.blob.decode("utf-8")
    for name, value in THEME.items():
        xml = re.sub(rf"(<a:{name}>).*?(</a:{name}>)", rf'\1<a:srgbClr val="{value}"/>\2', xml, flags=re.S)
    part._blob = xml.encode("utf-8")
    layouts = prs.slide_master.slide_layouts
    for layout in list(layouts):                        # this talk uses two layouts
        if layout.name not in ("Title Slide", "Title Only"):
            layouts.remove(layout)
    spots = {"TITLE": (0.6, 0.4, 12.1, 0.8), "SLIDE_NUMBER": (11.9, 6.98, 0.8, 0.3), "FOOTER": (0.6, 6.98, 8, 0.3),
             "BODY": (0.6, 1.5, 12.1, 5.2), "CENTER_TITLE": (0.9, 1.9, 11.5, 1.7), "SUBTITLE": (0.9, 3.75, 11.5, 0.9)}
    for holder in (prs.slide_master, *layouts):
        for p in list(holder.placeholders):
            if _kind(p) == "DATE":
                p._element.getparent().remove(p._element)
            else:
                _place(p, *spots[_kind(p)])
                if _kind(p) == "TITLE":
                    p.text_frame.vertical_anchor, p.text_frame.margin_left = MIDDLE, 0
    level = prs.slide_master._element.find(qn("p:txStyles")).find(qn("p:titleStyle")).find(qn("a:lvl1pPr"))
    level.set("algn", "l")
    run = level.find(qn("a:defRPr"))
    run.set("sz", "3000")
    run.set("b", "1")
    run.find(qn("a:solidFill"))[0].set("val", "tx2")
    first = layouts.get_by_name("Title Slide")
    first.background.fill.solid()
    first.background.fill.fore_color.theme_color = DARK


_setup()


def joined(notes):
    """Undo the line wrapping of the source: a short line that ends a sentence ends the paragraph."""
    out = ""
    for line in notes.strip().split("\n"):
        out += line + ("\n" if line.endswith(".") and len(line) < 112 else " ")
    return out.strip()


def new(title, notes):
    s = prs.slides.add_slide(prs.slide_layouts.get_by_name("Title Only"))
    s.shapes.title.text = title
    s.notes_slide.notes_text_frame.text = joined(notes)
    for p in s.slide_layout.placeholders:               # python-pptx leaves these two out
        if _kind(p) in ("SLIDE_NUMBER", "FOOTER"):
            e = copy.deepcopy(p._element)
            s.shapes._spTree.append(e)
            if _kind(p) == "FOOTER":
                write(Shape(e, s.shapes).text_frame, "Computer vision subsystem  |  Pham Anh Quan", 10, GREY,
                      anchor=MIDDLE)
    return s


def cover(title, subtitle, lines, notes):
    s = prs.slides.add_slide(prs.slide_layouts.get_by_name("Title Slide"))
    s.notes_slide.notes_text_frame.text = joined(notes)
    write(s.shapes.title.text_frame, title, 44, WHITE, True, anchor=MSO_ANCHOR.BOTTOM)
    write(next(p for p in s.placeholders if _kind(p) == "SUBTITLE").text_frame, subtitle, 24, SKY)
    text(s, 0.9, 5.2, 11.5, 1.2, lines, 16, WHITE)
    for p in list(s.placeholders):
        if _kind(p) in ("SLIDE_NUMBER", "FOOTER"):
            p._element.getparent().remove(p._element)
    return s


def write(f, runs, size, color, bold=False, align=LEFT, anchor=TOP, font=None, space=6):
    """``runs``: a string, or a list of paragraphs; a paragraph is a string or a list of (text, style)."""
    f.word_wrap, f.vertical_anchor = True, anchor
    f.margin_left = f.margin_right = f.margin_top = f.margin_bottom = 0
    for i, p in enumerate([runs] if isinstance(runs, str) else runs):
        para = f.paragraphs[0] if i == 0 else f.add_paragraph()
        para.alignment, para.space_after = align, Pt(space)
        for value, how in ([(p, {})] if isinstance(p, str) else p):
            r = para.add_run()
            r.text = value
            r.font.size, r.font.bold = Pt(how.get("size", size)), how.get("bold", bold)
            r.font.color.theme_color = how.get("color", color)
            if "sub" in how:
                r.font._element.set("baseline", "-25000")
            if font:
                r.font.name = font


def text(s, x, y, w, h, runs, size=18, color=INK, bold=False, align=LEFT, anchor=TOP, font=None, space=6):
    t = s.shapes.add_textbox(*(Inches(v) for v in (x, y, w, h)))
    write(t.text_frame, runs, size, color, bold, align, anchor, font, space)
    return t


def card(s, x, y, w, h, runs, fill=PALE, size=16, color=INK, bold=False, align=CENTER, font=None, space=2,
         anchor=MIDDLE, pad=0.15):
    c = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, *(Inches(v) for v in (x, y, w, h)))
    c.adjustments[0] = min(0.12, 0.1 / min(w, h))
    c.fill.solid()
    c.fill.fore_color.theme_color = fill
    c.line.fill.background()
    c.shadow.inherit = False
    write(c.text_frame, runs, size, color, bold, align, anchor, font, space)
    c.text_frame.margin_left = c.text_frame.margin_right = Inches(pad)
    c.text_frame.margin_top = c.text_frame.margin_bottom = Inches(0.06 if anchor == MIDDLE else pad)
    return c


def big(s, x, y, w, number, label, color=TEAL, h=1.25):
    card(s, x, y, w, h, [[(number, {"size": 28, "bold": True, "color": color})], [(label, {"size": 14})]])


def formula(s, x, y, w, h, value, size=24):
    card(s, x, y, w, h, value, size=size, color=DARK, font="Cambria Math")


def arrow(s, x1, y1, x2, y2):
    a = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, *(Inches(v) for v in (x1, y1, x2, y2)))
    a.line.color.theme_color, a.line.width = GREY, Pt(2)
    line = a.line._get_or_add_ln()
    line.append(line.makeelement(qn("a:tailEnd"), {"type": "triangle"}))


def picture(s, source, x, y, w, alt):
    p = s.shapes.add_picture(source if isinstance(source, io.BytesIO) else str(source), Inches(x), Inches(y), Inches(w))
    p._element.nvPicPr.cNvPr.set("descr", alt)


def jpeg(im):
    return io.BytesIO(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes())


def frame(clip, at):
    """The middle 4:3 part of one frame of a development clip."""
    cap = cv2.VideoCapture(str(next((ROOT / "data/gemini").glob(f"{clip}_*.mp4"))))
    cap.set(cv2.CAP_PROP_POS_MSEC, at * 1000)
    ok, im = cap.read()
    assert ok, clip
    return jpeg(im[:660, 200:1080])              # the last rows of clip 3 are black


def chart(s, kind, x, y, w, h, categories, series, colors, axis=None, top=None, unit=None, labels=None, xaxis=None):
    """A native chart. ``series``: {name: values}; ``labels``: number format of the data labels, None for none."""
    data = CategoryChartData()
    data.categories = categories
    for name, values in series.items():
        data.add_series(name, values)
    c = s.shapes.add_chart(kind, *(Inches(v) for v in (x, y, w, h)), data).chart
    c.font.size, c.font.name, c.font.color.theme_color = Pt(14), "Calibri", INK
    c.has_legend, c.legend.position, c.legend.include_in_layout = True, XL_LEGEND_POSITION.TOP, False
    c.has_title = False
    v = c.value_axis
    v.minimum_scale = 0
    v.major_gridlines.format.line.color.rgb = RGBColor(0xD9, 0xE2, 0xE5)
    v.format.line.fill.background()
    if top:
        v.maximum_scale, v.major_unit = top, unit
    if axis is None:
        v.visible = v.has_major_gridlines = False
    for a, name in ((v, axis), (c.category_axis, xaxis)):
        if name:
            a.has_title = True
            a.axis_title.text_frame.text = name
            a.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
            a.axis_title.text_frame.paragraphs[0].runs[0].font.bold = False
            a.axis_title.text_frame.paragraphs[0].runs[0].font.name = "Calibri"
    bars = kind == XL_CHART_TYPE.COLUMN_CLUSTERED
    if bars:
        c.plots[0].gap_width, c.plots[0].overlap = 70, -5
    for i, (one, col) in enumerate(zip(c.plots[0].series, colors, strict=True)):
        if bars:
            one.format.fill.solid()
            one.format.fill.fore_color.theme_color = col
        else:
            one.smooth = False
            one.format.line.color.theme_color, one.format.line.width = col, Pt(3.5)
            if kind == XL_CHART_TYPE.LINE_MARKERS:
                one.marker.size = 10
                one.marker.format.fill.solid()
                one.marker.format.fill.fore_color.theme_color = one.marker.format.line.color.theme_color = col
        if labels:
            d = one.data_labels
            d.show_value, d.number_format, d.number_format_is_linked = True, labels, False
            d.position = (XL_LABEL_POSITION.OUTSIDE_END if bars else
                          (XL_LABEL_POSITION.ABOVE, XL_LABEL_POSITION.BELOW)[i])
            d.font.size, d.font.bold = Pt(16), True
            d.font.color.theme_color = INK
    return c


def table(s, x, y, w, rows, widths, size=15, row_h=0.5):
    t = s.shapes.add_table(len(rows), len(rows[0]), *(Inches(v) for v in (x, y, w, row_h * len(rows)))).table
    for c, share in enumerate(widths):
        t.columns[c].width = Inches(w * share / sum(widths))
    for r, row in enumerate(rows):
        t.rows[r].height = Inches(row_h)
        for c, value in enumerate(row):
            cell = t.cell(r, c)
            cell.fill.solid()
            cell.fill.fore_color.theme_color = DARK if r == 0 else (PALE if r % 2 == 0 else WHITE)
            write(cell.text_frame, value, size, WHITE if r == 0 else INK, bold=r == 0 or c == 0, space=0)
            cell.vertical_anchor = MIDDLE
            cell.margin_left = cell.margin_right = Inches(0.12)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
