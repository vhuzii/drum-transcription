"""Helpers that render a thesis into DOCX following DSTU 3008:2015 layout.

Layout: A4, margins left 30 / right 10 / top 20 / bottom 20 mm, Times New Roman
14 pt, line spacing 1.5, first-line indent 1.25 cm, justified text, page numbers
at the top-centre (title page unnumbered).
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

FONT = "Times New Roman"
MONO = "Courier New"
_INLINE = re.compile(r"(\*\*.+?\*\*|`.+?`)")
_CITE = re.compile(r"\[\[(\w+)\]\]")
_REF = re.compile(r"<<(\w+):(\w+)>>")


def _force_fonts(element_rpr, name: str) -> None:
    rfonts = element_rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        element_rpr.append(rfonts)
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rfonts.get(qn(attr)) is not None:
            del rfonts.attrib[qn(attr)]
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(attr), name)


def _style_font(style, size: float, *, bold: bool = False, italic: bool = False) -> None:
    style.font.name = FONT
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.italic = italic
    style.font.color.rgb = RGBColor(0, 0, 0)
    _force_fonts(style.element.get_or_add_rPr(), FONT)


def _run(paragraph, text: str, *, size: float = 14, bold=None, italic=None, mono=False):
    run = paragraph.add_run(text)
    name = MONO if mono else FONT
    run.font.name = name
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    _force_fonts(run._element.get_or_add_rPr(), name)
    return run


def _field(paragraph, instruction: str, placeholder: str = "1", size: float = 14) -> None:
    run = paragraph.add_run()
    run.font.name = FONT
    run.font.size = Pt(size)
    for kind in ("begin", None, "separate", "text", "end"):
        if kind is None:
            element = OxmlElement("w:instrText")
            element.set(qn("xml:space"), "preserve")
            element.text = f" {instruction} "
        elif kind == "text":
            element = OxmlElement("w:t")
            element.text = placeholder
        else:
            element = OxmlElement("w:fldChar")
            element.set(qn("w:fldCharType"), kind)
        run._r.append(element)


class ThesisBuilder:
    """Stateful DOCX writer with automatic numbering and citation tracking."""

    def __init__(self, bibliography: dict[str, str], labels: dict[str, str] | None = None):
        self.bibliography = bibliography
        self.labels: dict[str, str] = labels or {}
        self.new_labels: dict[str, str] = {}
        self.cited: list[str] = []
        self.chapter = 0
        self.counters = {"tab": 0, "fig": 0, "eq": 0}
        self.doc = Document()
        self._setup()

    # ------------------------------------------------------------------ setup
    def _setup(self) -> None:
        section = self.doc.sections[0]
        section.orientation = WD_ORIENT.PORTRAIT
        section.page_width, section.page_height = Cm(21.0), Cm(29.7)
        section.left_margin, section.right_margin = Cm(3.0), Cm(1.0)
        section.top_margin = section.bottom_margin = Cm(2.0)
        section.header_distance = Cm(1.0)
        section.different_first_page_header_footer = True

        styles = self.doc.styles
        normal = styles["Normal"]
        _style_font(normal, 14)
        fmt = normal.paragraph_format
        fmt.line_spacing = 1.5
        fmt.first_line_indent = Cm(1.25)
        fmt.space_before = fmt.space_after = Pt(0)
        fmt.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

        for name, size in (("Heading 1", 14), ("Heading 2", 14), ("Heading 3", 14)):
            style = styles[name]
            _style_font(style, size, bold=True, italic=(name == "Heading 3"))
            style.paragraph_format.keep_with_next = True
            style.paragraph_format.line_spacing = 1.5
        h1 = styles["Heading 1"].paragraph_format
        h1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        h1.first_line_indent = Cm(0)
        h1.space_after = Pt(12)
        for name in ("Heading 2", "Heading 3"):
            fmt2 = styles[name].paragraph_format
            fmt2.alignment = WD_ALIGN_PARAGRAPH.LEFT
            fmt2.first_line_indent = Cm(1.25)
            fmt2.space_before, fmt2.space_after = Pt(12), Pt(6)

        # Page number: top centre, not on the title page.
        header = section.header
        paragraph = header.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.first_line_indent = Cm(0)
        _field(paragraph, "PAGE", "2", 14)

        settings = self.doc.settings.element
        update = OxmlElement("w:updateFields")
        update.set(qn("w:val"), "true")
        settings.append(update)

    # ---------------------------------------------------------------- expand
    def _cite(self, key: str) -> str:
        if key not in self.bibliography:
            raise KeyError(f"Unknown bibliography key: {key}")
        if key not in self.cited:
            self.cited.append(key)
        return f"[{self.cited.index(key) + 1}]"

    def _expand(self, text: str) -> str:
        text = _CITE.sub(lambda m: self._cite(m.group(1)), text)
        return _REF.sub(lambda m: self.labels.get(f"{m.group(1)}:{m.group(2)}", "?"), text)

    def _rich(self, paragraph, text: str, *, size: float = 14, bold=None, italic=None) -> None:
        for chunk in _INLINE.split(self._expand(text)):
            if not chunk:
                continue
            if chunk.startswith("**") and chunk.endswith("**"):
                _run(paragraph, chunk[2:-2], size=size, bold=True, italic=italic)
            elif chunk.startswith("`") and chunk.endswith("`"):
                _run(paragraph, chunk[1:-1], size=size - 2, mono=True)
            else:
                _run(paragraph, chunk, size=size, bold=bold, italic=italic)

    def _number(self, kind: str, key: str | None) -> str:
        self.counters[kind] += 1
        label = f"{self.chapter}.{self.counters[kind]}"
        if key:
            self.new_labels[f"{kind}:{key}"] = label
        return label

    # ------------------------------------------------------------- structure
    def page_break(self) -> None:
        self.doc.add_page_break()

    def plain_title(self, text: str, *, page_break: bool = True) -> None:
        """Centered bold caption that is *not* a TOC heading (e.g. annotation)."""
        paragraph = self.doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.first_line_indent = Cm(0)
        paragraph.paragraph_format.page_break_before = page_break
        paragraph.paragraph_format.space_after = Pt(12)
        _run(paragraph, text, bold=True)

    def h1(self, text: str, *, chapter: bool = False) -> None:
        if chapter:
            self.chapter += 1
            self.counters = {"tab": 0, "fig": 0, "eq": 0}
        paragraph = self.doc.add_paragraph(style="Heading 1")
        paragraph.paragraph_format.page_break_before = True
        paragraph.add_run(text)

    def h2(self, text: str) -> None:
        self.doc.add_paragraph(text, style="Heading 2")

    def h3(self, text: str) -> None:
        self.doc.add_paragraph(text, style="Heading 3")

    def p(self, text: str) -> None:
        self._rich(self.doc.add_paragraph(), text)

    def bullets(self, items: list[str]) -> None:
        for item in items:
            paragraph = self.doc.add_paragraph()
            self._rich(paragraph, f"– {item}")

    def numbered(self, items: list[str]) -> None:
        for index, item in enumerate(items, start=1):
            paragraph = self.doc.add_paragraph()
            self._rich(paragraph, f"{index}) {item}")

    def formula(self, text: str, key: str | None = None) -> None:
        label = self._number("eq", key)
        paragraph = self.doc.add_paragraph()
        fmt = paragraph.paragraph_format
        fmt.first_line_indent = Cm(0)
        fmt.tab_stops.add_tab_stop(Cm(8.5), WD_TAB_ALIGNMENT.CENTER)
        fmt.tab_stops.add_tab_stop(Cm(17.0), WD_TAB_ALIGNMENT.RIGHT)
        _run(paragraph, "\t")
        _run(paragraph, self._expand(text), italic=True)
        _run(paragraph, f"\t({label})")

    def code(self, text: str) -> None:
        for line in text.strip("\n").splitlines():
            paragraph = self.doc.add_paragraph()
            fmt = paragraph.paragraph_format
            fmt.first_line_indent = Cm(0)
            fmt.line_spacing = 1.0
            fmt.alignment = WD_ALIGN_PARAGRAPH.LEFT
            _run(paragraph, line if line else " ", size=10, mono=True)

    # ---------------------------------------------------------------- tables
    def table(
        self,
        caption: str,
        header: list[str],
        rows: list[list[str]],
        *,
        key: str | None = None,
        widths_cm: list[float] | None = None,
    ) -> None:
        label = self._number("tab", key)
        cap = self.doc.add_paragraph()
        cap.paragraph_format.first_line_indent = Cm(0)
        cap.paragraph_format.keep_with_next = True
        cap.alignment = WD_ALIGN_PARAGRAPH.LEFT
        _run(cap, f"Таблиця {label} — {self._expand(caption)}")

        table = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        for col, title in enumerate(header):
            self._cell(table.cell(0, col), title, bold=True, center=True)
        for row_index, row in enumerate(rows, start=1):
            for col, value in enumerate(row):
                numeric = bool(re.fullmatch(r"[\d\s,.\-–/±%]+", value.strip())) and value.strip()
                self._cell(table.cell(row_index, col), value, center=bool(numeric) or col > 0)
        if widths_cm:
            for row in table.rows:
                for col, width in enumerate(widths_cm):
                    row.cells[col].width = Cm(width)
        spacer = self.doc.add_paragraph()
        spacer.paragraph_format.first_line_indent = Cm(0)
        spacer.paragraph_format.line_spacing = 1.0

    def _cell(self, cell, text: str, *, bold: bool = False, center: bool = False) -> None:
        paragraph = cell.paragraphs[0]
        fmt = paragraph.paragraph_format
        fmt.first_line_indent = Cm(0)
        fmt.line_spacing = 1.0
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT
        self._rich(paragraph, text, size=12, bold=bold or None)

    # --------------------------------------------------------------- figures
    def figure(self, path: Path, caption: str, *, key: str | None = None, width_cm: float = 15.0):
        label = self._number("fig", key)
        paragraph = self.doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.first_line_indent = Cm(0)
        paragraph.paragraph_format.keep_with_next = True
        paragraph.paragraph_format.line_spacing = 1.0
        paragraph.add_run().add_picture(str(path), width=Cm(width_cm))
        cap = self.doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.first_line_indent = Cm(0)
        cap.paragraph_format.space_after = Pt(8)
        _run(cap, f"Рисунок {label} — {self._expand(caption)}")

    # ------------------------------------------------------------------- TOC
    def toc(self) -> None:
        self.plain_title("ЗМІСТ")
        paragraph = self.doc.add_paragraph()
        paragraph.paragraph_format.first_line_indent = Cm(0)
        _field(
            paragraph,
            'TOC \\o "1-2" \\h \\z \\u',
            "Щоб побачити зміст: правою кнопкою миші → «Оновити поле» (або F9).",
            14,
        )

    def bibliography_section(self) -> None:
        self.h1("СПИСОК ВИКОРИСТАНИХ ДЖЕРЕЛ")
        for number, key in enumerate(self.cited, start=1):
            paragraph = self.doc.add_paragraph()
            self._rich(paragraph, f"{number}. {self.bibliography[key]}")
        unused = [k for k in self.bibliography if k not in self.cited]
        if unused:
            raise ValueError(f"Bibliography entries never cited: {unused}")

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.doc.save(str(path))
        return path
