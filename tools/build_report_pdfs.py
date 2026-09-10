from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    Frame,
    Image,
    KeepTogether,
    LongTable,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents


ROOT = Path(__file__).resolve().parents[1]
PAGE_W, PAGE_H = A4
MARGIN_L = 18 * mm
MARGIN_R = 18 * mm
MARGIN_T = 19 * mm
MARGIN_B = 17 * mm
CONTENT_W = PAGE_W - MARGIN_L - MARGIN_R

ACCENTS = {
    "DeepSeek": "#245C76",
    "智谱 GLM": "#5A4E9D",
    "Moonshot AI / Kimi": "#7B3F72",
}


def register_fonts():
    candidates = [
        (
            "/System/Library/Fonts/STHeiti Light.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc",
        ),
        (
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
        ),
    ]
    for regular, bold in candidates:
        if os.path.exists(regular) and os.path.exists(bold):
            try:
                pdfmetrics.registerFont(TTFont("CNRegular", regular))
                pdfmetrics.registerFont(TTFont("CNBold", bold))
                return "CNRegular", "CNBold"
            except Exception:
                continue
    raise RuntimeError("No usable Chinese font found")


REGULAR, BOLD = register_fonts()


class AccentRule(Flowable):
    def __init__(self, width, color, thickness=1.2):
        super().__init__()
        self.width = width
        self.height = 5
        self.color = color
        self.thickness = thickness

    def draw(self):
        self.canv.setStrokeColor(self.color)
        self.canv.setLineWidth(self.thickness)
        self.canv.line(0, 3, self.width, 3)


class ReportDocTemplate(BaseDocTemplate):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._bookmark_id = 0

    def beforeDocument(self):
        # multiBuild lays the document out more than once while resolving the
        # table of contents. Bookmark keys must be identical on every pass or
        # the TOC will never converge.
        self._bookmark_id = 0

    def afterFlowable(self, flowable):
        if not isinstance(flowable, Paragraph):
            return
        level = getattr(flowable, "outline_level", None)
        if level is None:
            return
        self._bookmark_id += 1
        key = f"heading-{self._bookmark_id}"
        title = flowable.getPlainText()
        self.canv.bookmarkPage(key)
        self.canv.addOutlineEntry(title, key, level=level, closed=False)
        self.notify("TOCEntry", (level, title, self.page, key))


def make_styles(accent):
    base = getSampleStyleSheet()
    return {
        "cover_kicker": ParagraphStyle(
            "cover_kicker", parent=base["Normal"], fontName=BOLD,
            fontSize=9.5, leading=14, tracking=1.1, textColor=accent, spaceAfter=7,
        ),
        "cover_title": ParagraphStyle(
            "cover_title", parent=base["Title"], fontName=BOLD,
            fontSize=27, leading=36, textColor=HexColor("#172033"),
            alignment=TA_LEFT, spaceAfter=8,
        ),
        "cover_subtitle": ParagraphStyle(
            "cover_subtitle", parent=base["Normal"], fontName=REGULAR,
            fontSize=11.5, leading=19, textColor=HexColor("#465167"), spaceAfter=12,
        ),
        "h1": ParagraphStyle(
            "h1", parent=base["Heading1"], fontName=BOLD, fontSize=17,
            leading=24, textColor=HexColor("#172033"), spaceBefore=11,
            spaceAfter=6, keepWithNext=True, wordWrap="CJK",
        ),
        "h2": ParagraphStyle(
            "h2", parent=base["Heading2"], fontName=BOLD, fontSize=12.3,
            leading=18, textColor=accent, spaceBefore=9, spaceAfter=4,
            keepWithNext=True, wordWrap="CJK",
        ),
        "h3": ParagraphStyle(
            "h3", parent=base["Heading3"], fontName=BOLD, fontSize=10.2,
            leading=15.5, textColor=HexColor("#34425C"), spaceBefore=7,
            spaceAfter=3, keepWithNext=True, wordWrap="CJK",
        ),
        "body": ParagraphStyle(
            "body", parent=base["BodyText"], fontName=REGULAR, fontSize=9.25,
            leading=15.4, textColor=HexColor("#273146"), alignment=TA_JUSTIFY,
            spaceAfter=5.5, wordWrap="CJK",
        ),
        "bullet": ParagraphStyle(
            "bullet", parent=base["BodyText"], fontName=REGULAR, fontSize=9.1,
            leading=15, textColor=HexColor("#273146"), leftIndent=13,
            firstLineIndent=-8, bulletIndent=3, spaceAfter=3.5, wordWrap="CJK",
        ),
        "small": ParagraphStyle(
            "small", parent=base["BodyText"], fontName=REGULAR, fontSize=7.7,
            leading=11.4, textColor=HexColor("#5D687C"), wordWrap="CJK",
        ),
        "table_head": ParagraphStyle(
            "table_head", parent=base["BodyText"], fontName=BOLD, fontSize=7.5,
            leading=10.7, textColor=colors.white, alignment=TA_CENTER, wordWrap="CJK",
        ),
        "table_cell": ParagraphStyle(
            "table_cell", parent=base["BodyText"], fontName=REGULAR, fontSize=7.45,
            leading=10.8, textColor=HexColor("#273146"), wordWrap="CJK",
        ),
        "callout": ParagraphStyle(
            "callout", parent=base["BodyText"], fontName=REGULAR, fontSize=9,
            leading=14.8, textColor=HexColor("#273146"), wordWrap="CJK",
        ),
        "code": ParagraphStyle(
            "code", parent=base["Code"], fontName=REGULAR, fontSize=7.7,
            leading=11.8, textColor=HexColor("#233047"), wordWrap="CJK",
        ),
        "toc_title": ParagraphStyle(
            "toc_title", parent=base["Heading1"], fontName=BOLD, fontSize=20,
            leading=28, textColor=HexColor("#172033"), spaceAfter=10,
        ),
        "toc0": ParagraphStyle(
            "toc0", parent=base["Normal"], fontName=BOLD, fontSize=9.5,
            leading=15, leftIndent=0, textColor=HexColor("#273146"),
        ),
        "toc1": ParagraphStyle(
            "toc1", parent=base["Normal"], fontName=REGULAR, fontSize=8.6,
            leading=13.5, leftIndent=11, textColor=HexColor("#4C5870"),
        ),
    }


def parse_frontmatter(lines):
    if not lines or lines[0].strip() != "---":
        return {}, lines
    metadata = {}
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            return metadata, lines[index + 1:]
        if ":" in lines[index]:
            key, value = lines[index].split(":", 1)
            metadata[key.strip()] = value.strip().strip('"')
    return {}, lines


INLINE_RE = re.compile(
    r"(\*\*.+?\*\*|\x60[^\x60]+\x60|\[[^\]]+\]\([^)]+\))"
)


def inline_markup(text):
    parts = []
    cursor = 0
    for match in INLINE_RE.finditer(text):
        parts.append(escape(text[cursor:match.start()]))
        token = match.group(0)
        if token.startswith("**"):
            parts.append(f"<b>{escape(token[2:-2])}</b>")
        elif token.startswith(chr(96)):
            parts.append(
                f"<font name='{REGULAR}' color='#394866'>{escape(token[1:-1])}</font>"
            )
        else:
            link_match = re.match(r"\[([^\]]+)\]\(([^)]+)\)", token)
            if link_match:
                label, href = link_match.groups()
                parts.append(
                    f"<link href={quoteattr(href)} color='#245C76'>{escape(label)}</link>"
                )
        cursor = match.end()
    parts.append(escape(text[cursor:]))
    return "".join(parts)


def paragraph(text, style):
    return Paragraph(inline_markup(text), style)


def callout(lines, styles, accent):
    text = " ".join(line.strip() for line in lines if line.strip())
    label = "解读"
    label_match = re.match(r"\*\*([^*]+)\*\*\s*(.*)", text)
    if label_match:
        label, text = label_match.groups()
        text = re.sub(r"^[：:]\s*", "", text)
    label_p = Paragraph(
        f"<font name='{BOLD}' color='{accent.hexval()}'>{escape(label)}</font>",
        styles["callout"],
    )
    body_p = paragraph(text, styles["callout"])
    table = Table([[label_p], [body_p]], colWidths=[CONTENT_W])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), HexColor("#F4F7FB")),
        ("BOX", (0, 0), (-1, -1), 0.7, accent),
        ("LINEBEFORE", (0, 0), (0, -1), 4.2, accent),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return KeepTogether([table, Spacer(1, 6)])


def split_table_row(line):
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def is_separator_row(cells):
    return all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in cells)


def make_table(rows, styles, accent):
    column_count = len(rows[0])
    normalized = [row + [""] * (column_count - len(row)) for row in rows]
    lengths = [
        max(len(row[col]) for row in normalized)
        for col in range(column_count)
    ]
    weights = [max(1.0, min(3.6, value ** 0.5)) for value in lengths]
    total = sum(weights)
    widths = [CONTENT_W * value / total for value in weights]
    data = [
        [paragraph(cell, styles["table_head"]) for cell in normalized[0]]
    ]
    data.extend(
        [paragraph(cell, styles["table_cell"]) for cell in row]
        for row in normalized[1:]
    )
    table = LongTable(data, colWidths=widths, repeatRows=1, splitByRow=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), accent),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, HexColor("#F4F6FA")]),
        ("GRID", (0, 0), (-1, -1), 0.35, HexColor("#D9DEE8")),
    ]))
    return [table, Spacer(1, 6)]


def report_image(image_path, alt, styles):
    with PILImage.open(image_path) as source:
        pixel_w, pixel_h = source.size
    natural_w = pixel_w * 72 / 220
    natural_h = pixel_h * 72 / 220
    max_w = CONTENT_W - 12 * mm
    max_h = 54 * mm
    scale = min(1.0, max_w / natural_w, max_h / natural_h)
    item = Image(
        str(image_path),
        width=natural_w * scale,
        height=natural_h * scale,
    )
    item.hAlign = "CENTER"
    caption = paragraph(alt, styles["small"])
    caption.alignment = TA_CENTER
    return KeepTogether([Spacer(1, 3), item, Spacer(1, 3), caption, Spacer(1, 5)])


def load_report(path):
    metadata, lines = parse_frontmatter(
        path.read_text(encoding="utf-8").splitlines()
    )
    title = metadata.get("title", path.stem)
    one_liner = ""
    for line in lines:
        if line.startswith("# "):
            title = line[2:].strip()
        if line.startswith(">") and "一句话判断" in line:
            one_liner = re.sub(r"^>\s*", "", line)
            one_liner = re.sub(r"\*\*一句话判断\*\*[：:]\s*", "", one_liner)
            break
    return metadata, lines, title, one_liner


def markdown_story(lines, source_path, styles, accent):
    story = []
    index = 0
    seen_title = False
    in_formula_comment = False
    fence = chr(96) * 3
    while index < len(lines):
        stripped = lines[index].strip()
        if stripped.startswith("<!-- formula-latex"):
            in_formula_comment = True
            index += 1
            continue
        if in_formula_comment:
            in_formula_comment = stripped != "-->"
            index += 1
            continue
        if not stripped:
            index += 1
            continue
        if stripped == "---":
            story.extend([
                Spacer(1, 4),
                AccentRule(CONTENT_W, HexColor("#D2D8E2"), 0.6),
                Spacer(1, 5),
            ])
            index += 1
            continue
        if stripped.startswith(fence):
            code_lines = []
            index += 1
            while index < len(lines) and not lines[index].strip().startswith(fence):
                code_lines.append(lines[index])
                index += 1
            index += 1
            code = "<br/>".join(
                escape(item).replace(" ", "&nbsp;") for item in code_lines
            )
            box = Table([[Paragraph(code or " ", styles["code"])]], colWidths=[CONTENT_W])
            box.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), HexColor("#F2F4F7")),
                ("BOX", (0, 0), (-1, -1), 0.5, HexColor("#D3D9E3")),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]))
            story.extend([box, Spacer(1, 6)])
            continue
        if stripped.startswith("#"):
            match = re.match(r"^(#{1,4})\s+(.+)", stripped)
            if match:
                level = len(match.group(1))
                text = match.group(2)
                if level == 1 and not seen_title:
                    seen_title = True
                    index += 1
                    continue
                style_name = "h1" if level == 2 else "h2" if level == 3 else "h3"
                item = paragraph(text, styles[style_name])
                item.outline_level = min(max(level - 2, 0), 1)
                story.append(item)
                if level == 2:
                    story.append(AccentRule(27 * mm, accent))
                index += 1
                continue
        if stripped.startswith(">"):
            quote_lines = []
            while index < len(lines) and lines[index].strip().startswith(">"):
                quote_lines.append(re.sub(r"^>\s?", "", lines[index].strip()))
                index += 1
            story.append(callout(quote_lines, styles, accent))
            continue
        if stripped.startswith("|"):
            rows = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                rows.append(split_table_row(lines[index]))
                index += 1
            rows = [row for row in rows if not is_separator_row(row)]
            if len(rows) >= 2:
                story.extend(make_table(rows, styles, accent))
            continue
        image_match = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", stripped)
        if image_match:
            alt, relative = image_match.groups()
            image_path = (source_path.parent / relative).resolve()
            if image_path.exists():
                story.append(report_image(image_path, alt, styles))
            else:
                story.append(callout([f"图片资源缺失：{relative}"], styles, HexColor("#A04444")))
            index += 1
            continue
        bullet_match = re.match(r"^[-*]\s+(.+)", stripped)
        number_match = re.match(r"^(\d+)\.\s+(.+)", stripped)
        if bullet_match or number_match:
            marker = "•" if bullet_match else number_match.group(1) + "."
            text = bullet_match.group(1) if bullet_match else number_match.group(2)
            story.append(
                Paragraph(
                    escape(marker) + "&nbsp;&nbsp;" + inline_markup(text),
                    styles["bullet"],
                )
            )
            index += 1
            continue
        paragraph_lines = [stripped]
        index += 1
        while index < len(lines):
            candidate = lines[index].strip()
            special = (
                not candidate
                or candidate.startswith("#")
                or candidate.startswith(">")
                or candidate.startswith("|")
                or candidate.startswith(fence)
                or candidate.startswith("<!-- formula-latex")
                or candidate == "---"
                or re.match(r"^[-*]\s+", candidate)
                or re.match(r"^\d+\.\s+", candidate)
                or re.match(r"!\[([^\]]*)\]\(([^)]+)\)", candidate)
            )
            if special:
                break
            paragraph_lines.append(candidate)
            index += 1
        story.append(paragraph(" ".join(paragraph_lines), styles["body"]))
    return story


def draw_cover(canvas, doc, metadata):
    accent = HexColor(ACCENTS.get(metadata.get("vendor", ""), "#315F7D"))
    canvas.saveState()
    canvas.setFillColor(accent)
    canvas.rect(0, PAGE_H - 8 * mm, PAGE_W, 8 * mm, stroke=0, fill=1)
    canvas.setFont(REGULAR, 7.2)
    canvas.setFillColor(HexColor("#707B90"))
    canvas.drawString(MARGIN_L, 9 * mm, "旗舰大模型技术报告中文精读")
    canvas.drawRightString(PAGE_W - MARGIN_R, 9 * mm, metadata.get("last_updated", ""))
    canvas.restoreState()


def draw_body(canvas, doc, metadata, title):
    canvas.saveState()
    canvas.setStrokeColor(HexColor("#DCE1EA"))
    canvas.setLineWidth(0.5)
    canvas.line(MARGIN_L, PAGE_H - 12 * mm, PAGE_W - MARGIN_R, PAGE_H - 12 * mm)
    canvas.setFont(REGULAR, 7.1)
    canvas.setFillColor(HexColor("#667186"))
    canvas.drawString(MARGIN_L, PAGE_H - 9.5 * mm, title)
    canvas.drawRightString(PAGE_W - MARGIN_R, PAGE_H - 9.5 * mm, "中文技术解读")
    canvas.line(MARGIN_L, 11.5 * mm, PAGE_W - MARGIN_R, 11.5 * mm)
    canvas.drawString(MARGIN_L, 8 * mm, metadata.get("source_version", "原始技术报告"))
    canvas.drawRightString(PAGE_W - MARGIN_R, 8 * mm, str(doc.page))
    canvas.restoreState()


def build(markdown_path):
    metadata, lines, title, one_liner = load_report(markdown_path)
    accent = HexColor(ACCENTS.get(metadata.get("vendor", ""), "#315F7D"))
    styles = make_styles(accent)
    output_path = markdown_path.with_suffix(".pdf")
    frame = Frame(
        MARGIN_L, MARGIN_B, CONTENT_W,
        PAGE_H - MARGIN_T - MARGIN_B, id="normal",
    )
    first = PageTemplate(
        id="first", frames=[frame],
        onPage=lambda canvas, doc: draw_cover(canvas, doc, metadata),
        autoNextPageTemplate="body",
    )
    body = PageTemplate(
        id="body", frames=[frame],
        onPage=lambda canvas, doc: draw_body(canvas, doc, metadata, title),
    )
    doc = ReportDocTemplate(
        str(output_path), pagesize=A4,
        leftMargin=MARGIN_L, rightMargin=MARGIN_R,
        topMargin=MARGIN_T, bottomMargin=MARGIN_B,
        title=title, author="awesome-llm-tech-reports",
        subject="旗舰大模型技术报告中文精读", creator="ReportLab",
    )
    doc.addPageTemplates([first, body])

    story = [Spacer(1, 23 * mm)]
    story.append(paragraph("FRONTIER MODEL TECHNICAL READING", styles["cover_kicker"]))
    story.append(paragraph(title, styles["cover_title"]))
    story.append(paragraph("架构、数据、训练、评测与证据边界的可追溯解读", styles["cover_subtitle"]))
    story.append(AccentRule(CONTENT_W, accent, 2.1))
    story.append(Spacer(1, 14 * mm))
    story.append(callout([one_liner], styles, accent))
    story.append(Spacer(1, 9 * mm))
    story.append(paragraph(
        "原始报告：" + metadata.get("source_version", "") + "  " + metadata.get("source", ""),
        styles["small"],
    ))
    story.append(paragraph(
        "说明：本文基于公开技术报告，区分论文事实、通用机制、合理解释和报告未说明；自拟案例不属于 benchmark 原题。",
        styles["small"],
    ))
    story.append(PageBreak())
    story.append(paragraph("目录", styles["toc_title"]))
    toc = TableOfContents()
    toc.levelStyles = [styles["toc0"], styles["toc1"]]
    story.append(toc)
    story.append(PageBreak())
    story.extend(markdown_story(lines, markdown_path, styles, accent))
    doc.multiBuild(story)
    return output_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("markdown", nargs="+", type=Path)
    args = parser.parse_args()
    for item in args.markdown:
        source = item if item.is_absolute() else ROOT / item
        result = build(source.resolve())
        print(result.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
