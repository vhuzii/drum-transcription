"""Render a thesis into DOCX following the LNU Faculty of Applied Mathematics and
Informatics guidelines (2023): A4, margins left 25 / right 10 / top 20 / bottom 20 mm,
Times New Roman 14 pt, 1.5 line spacing, 1.25 cm first-line indent, justified text,
page number in the top-right corner (not on the title page).
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

FONT = "Times New Roman"
MONO = "Courier New"
TEXT_WIDTH_CM = 21.0 - 2.5 - 1.0
_INLINE = re.compile(r"(\*\*.+?\*\*|`.+?`|_\{.+?\}|\^\{.+?\})")
_CITE = re.compile(r"\[\[([\w,\s]+)\]\]")
_REF = re.compile(r"<<(\w+):(\w+)>>")
# Ukrainian letters allowed for list items and appendices (no Ґ, Є, З, І, Ї, Й, О, Ч, Ь).
LIST_LETTERS = "абвгдежиклмнпрстуфхцшщюя"
APPENDIX_LETTERS = "АБВДЕЖКЛМНПРСТУФХЦШЩЮЯ"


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


def _run(paragraph, text: str, *, size: float = 14, bold=None, italic=None, mono=False,
         sub=False, sup=False):
    run = paragraph.add_run(text)
    name = MONO if mono else FONT
    run.font.name = name
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if sub:
        run.font.subscript = True
    if sup:
        run.font.superscript = True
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


def _no_borders(table) -> None:
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), "nil")
        borders.append(element)
    tbl_pr.append(borders)


def _repeat_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    element = OxmlElement("w:tblHeader")
    element.set(qn("w:val"), "true")
    tr_pr.append(element)


def bib_sort_key(entry: str) -> tuple[int, str]:
    """Cyrillic entries first, then Latin; alphabetical inside each group."""
    first = entry.strip()[0]
    return (0 if "\u0400" <= first <= "\u04ff" else 1, entry.lower())


class ThesisBuilder:
    """Stateful DOCX writer with automatic numbering of sections, figures, tables,
    formulas and alphabetically ordered citations."""

    def __init__(self, bibliography: dict[str, str], labels: dict[str, str] | None = None):
        self.bibliography = bibliography
        ordered = sorted(bibliography, key=lambda k: bib_sort_key(bibliography[k]))
        self.bib_number = {key: i for i, key in enumerate(ordered, start=1)}
        self.labels: dict[str, str] = labels or {}
        self.new_labels: dict[str, str] = {}
        self.cited: set[str] = set()
        self.chapter: str = "0"
        self.section = 0
        self.subsection = 0
        self.counters = {"tab": 0, "fig": 0, "eq": 0}
        self.appendix_index = 0
        self.doc = Document()
        self._setup()

    # ------------------------------------------------------------------ setup
    def _setup(self) -> None:
        section = self.doc.sections[0]
        section.orientation = WD_ORIENT.PORTRAIT
        section.page_width, section.page_height = Cm(21.0), Cm(29.7)
        section.left_margin, section.right_margin = Cm(2.5), Cm(1.0)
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
        fmt.widow_control = True

        for name in ("Heading 1", "Heading 2", "Heading 3"):
            style = styles[name]
            _style_font(style, 14, bold=True)
            style.paragraph_format.keep_with_next = True
            style.paragraph_format.line_spacing = 1.5
        h1 = styles["Heading 1"].paragraph_format
        h1.alignment = WD_ALIGN_PARAGRAPH.CENTER
        h1.first_line_indent = Cm(0)
        h1.space_before = Pt(0)
        h1.space_after = Pt(21)
        for name in ("Heading 2", "Heading 3"):
            fmt2 = styles[name].paragraph_format
            fmt2.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            fmt2.first_line_indent = Cm(1.25)
            fmt2.space_before, fmt2.space_after = Pt(12), Pt(6)

        header = section.header
        paragraph = header.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        paragraph.paragraph_format.first_line_indent = Cm(0)
        _field(paragraph, "PAGE", "2", 14)

        settings = self.doc.settings.element
        update = OxmlElement("w:updateFields")
        update.set(qn("w:val"), "true")
        settings.append(update)

    # ---------------------------------------------------------------- expand
    def _cite(self, keys: str) -> str:
        numbers = []
        for key in (k.strip() for k in keys.split(",")):
            if key not in self.bibliography:
                raise KeyError(f"Unknown bibliography key: {key}")
            self.cited.add(key)
            numbers.append(self.bib_number[key])
        numbers.sort()
        parts: list[str] = []
        start = prev = numbers[0]
        for n in [*numbers[1:], None]:
            if n is not None and n == prev + 1:
                prev = n
                continue
            parts.append(str(start) if start == prev else
                         f"{start}, {prev}" if prev == start + 1 else f"{start}–{prev}")
            if n is not None:
                start = prev = n
        return "[" + ", ".join(parts) + "]"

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
            elif chunk.startswith("_{") and chunk.endswith("}"):
                _run(paragraph, chunk[2:-1], size=size, bold=bold, italic=italic, sub=True)
            elif chunk.startswith("^{") and chunk.endswith("}"):
                _run(paragraph, chunk[2:-1], size=size, bold=bold, italic=italic, sup=True)
            else:
                _run(paragraph, chunk, size=size, bold=bold, italic=italic)

    # ------------------------------------------------------------- structure
    def page_break(self) -> None:
        self.doc.add_page_break()

    def paragraph(self, *, align=WD_ALIGN_PARAGRAPH.LEFT, indent_cm: float = 0.0,
                  spacing: float = 1.0, before: float = 0, after: float = 0):
        paragraph = self.doc.add_paragraph()
        paragraph.alignment = align
        fmt = paragraph.paragraph_format
        fmt.first_line_indent = Cm(indent_cm)
        fmt.line_spacing = spacing
        fmt.space_before, fmt.space_after = Pt(before), Pt(after)
        return paragraph

    def plain_title(self, text: str, *, page_break: bool = True) -> None:
        """Centered title that is not a TOC entry (e.g. ЗМІСТ)."""
        paragraph = self.paragraph(align=WD_ALIGN_PARAGRAPH.CENTER, spacing=1.5, after=21)
        paragraph.paragraph_format.page_break_before = page_break
        _run(paragraph, text.upper(), bold=True)

    def structural(self, text: str) -> None:
        """Unnumbered structural element (ВСТУП, ВИСНОВКИ ...) on a new page."""
        paragraph = self.doc.add_paragraph(style="Heading 1")
        paragraph.paragraph_format.page_break_before = True
        paragraph.add_run(text.upper())

    def chapter_title(self, text: str) -> None:
        self.chapter = str(int(self.chapter) + 1)
        self.section = 0
        self.counters = {"tab": 0, "fig": 0, "eq": 0}
        paragraph = self.doc.add_paragraph(style="Heading 1")
        paragraph.paragraph_format.page_break_before = True
        paragraph.add_run(f"{self.chapter} {text.upper()}")

    def h2(self, text: str) -> None:
        self.section += 1
        self.subsection = 0
        self.doc.add_paragraph(f"{self.chapter}.{self.section} {text}", style="Heading 2")

    def h3(self, text: str) -> None:
        self.subsection += 1
        self.doc.add_paragraph(
            f"{self.chapter}.{self.section}.{self.subsection} {text}", style="Heading 3"
        )

    def appendix(self, title: str) -> None:
        letter = APPENDIX_LETTERS[self.appendix_index]
        self.appendix_index += 1
        self.chapter = letter
        self.counters = {"tab": 0, "fig": 0, "eq": 0}
        paragraph = self.doc.add_paragraph(style="Heading 1")
        paragraph.paragraph_format.page_break_before = True
        paragraph.add_run(f"Додаток {letter}")
        paragraph.add_run().add_break(WD_BREAK.LINE)
        paragraph.add_run(title)

    def _label(self, kind: str, key: str | None) -> str:
        self.counters[kind] += 1
        label = f"{self.chapter}.{self.counters[kind]}"
        if key:
            self.new_labels[f"{kind}:{key}"] = label
        return label

    def p(self, text: str) -> None:
        self._rich(self.doc.add_paragraph(), text)

    def bullets(self, items: list[str]) -> None:
        for item in items:
            self._rich(self.doc.add_paragraph(), f"– {item}")

    def enum(self, items: list[str]) -> None:
        for letter, item in zip(LIST_LETTERS, items, strict=False):
            self._rich(self.doc.add_paragraph(), f"{letter}) {item}")

    def numbered(self, items: list[str]) -> None:
        for index, item in enumerate(items, start=1):
            self._rich(self.doc.add_paragraph(), f"{index}) {item}")

    def formula(self, text: str, key: str | None = None) -> None:
        label = self._label("eq", key)
        paragraph = self.paragraph(spacing=1.5, before=6, after=6)
        fmt = paragraph.paragraph_format
        fmt.tab_stops.add_tab_stop(Cm(TEXT_WIDTH_CM / 2), WD_TAB_ALIGNMENT.CENTER)
        fmt.tab_stops.add_tab_stop(Cm(TEXT_WIDTH_CM), WD_TAB_ALIGNMENT.RIGHT)
        _run(paragraph, "\t")
        self._rich(paragraph, text, italic=True)
        _run(paragraph, f"\t({label})")

    def where(self, items: list[str]) -> None:
        """Explanation of formula symbols: first line starts with «де», one symbol per line."""
        for index, item in enumerate(items):
            end = "." if index == len(items) - 1 else ";"
            prefix = "де " if index == 0 else ""
            paragraph = self.doc.add_paragraph()
            if index:
                paragraph.paragraph_format.first_line_indent = Cm(1.25 + 0.75)
            self._rich(paragraph, f"{prefix}{item}{end}")

    def code(self, text: str) -> None:
        for line in text.strip("\n").splitlines():
            paragraph = self.paragraph()
            _run(paragraph, line if line else " ", size=10, mono=True)
        self.paragraph()

    # ---------------------------------------------------------------- tables
    def table(
        self,
        caption: str,
        header: list[str],
        rows: list[list[str]],
        *,
        key: str | None = None,
        widths_cm: list[float] | None = None,
        size: float = 12,
    ) -> None:
        label = self._label("tab", key)
        cap = self.paragraph(align=WD_ALIGN_PARAGRAPH.RIGHT, spacing=1.5, before=6)
        cap.paragraph_format.keep_with_next = True
        _run(cap, f"Таблиця {label} – {self._expand(caption)}")

        table = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        _repeat_header(table.rows[0])
        for col, title in enumerate(header):
            self._cell(table.cell(0, col), title, bold=True, center=True, size=size)
        for row_index, row in enumerate(rows, start=1):
            for col, value in enumerate(row):
                numeric = bool(re.fullmatch(r"[\d\s,.\-–/±%+×]+", value.strip()))
                self._cell(table.cell(row_index, col), value, center=numeric, size=size)
        if widths_cm:
            for row in table.rows:
                for col, width in enumerate(widths_cm):
                    row.cells[col].width = Cm(width)
        self.paragraph(spacing=1.0, after=6)

    def _cell(self, cell, text: str, *, bold: bool = False, center: bool = False,
              size: float = 12) -> None:
        paragraph = cell.paragraphs[0]
        fmt = paragraph.paragraph_format
        fmt.first_line_indent = Cm(0)
        fmt.line_spacing = 1.0
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT
        self._rich(paragraph, text, size=size, bold=bold or None)

    def definitions(self, items: list[tuple[str, str]]) -> None:
        """Two-column list (term – description) without borders, alphabetical order."""
        table = self.doc.add_table(rows=len(items), cols=2)
        _no_borders(table)
        for row, (term, description) in zip(table.rows, sorted(items, key=lambda t: t[0].lower()),
                                            strict=True):
            row.cells[0].width, row.cells[1].width = Cm(3.5), Cm(14.0)
            for cell, text in ((row.cells[0], term), (row.cells[1], f"– {description}")):
                paragraph = cell.paragraphs[0]
                paragraph.paragraph_format.first_line_indent = Cm(0)
                paragraph.paragraph_format.line_spacing = 1.5
                paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
                self._rich(paragraph, text)

    # --------------------------------------------------------------- figures
    def figure(self, path: Path, caption: str, *, key: str | None = None,
               width_cm: float = 15.0, note: str | None = None) -> None:
        label = self._label("fig", key)
        paragraph = self.paragraph(align=WD_ALIGN_PARAGRAPH.CENTER, before=6)
        paragraph.paragraph_format.keep_with_next = True
        paragraph.add_run().add_picture(str(path), width=Cm(width_cm))
        if note:
            explanation = self.paragraph(align=WD_ALIGN_PARAGRAPH.CENTER, spacing=1.0)
            explanation.paragraph_format.keep_with_next = True
            self._rich(explanation, note, size=12)
        cap = self.paragraph(align=WD_ALIGN_PARAGRAPH.CENTER, spacing=1.5, after=6)
        _run(cap, f"Рисунок {label} – {self._expand(caption)}")

    # ------------------------------------------------------------------- TOC
    def toc(self) -> None:
        self.plain_title("ЗМІСТ")
        paragraph = self.paragraph()
        _field(
            paragraph,
            'TOC \\o "1-2" \\h \\z \\u',
            "Зміст оновиться при відкритті документа (або: правою кнопкою → «Оновити поле»).",
            14,
        )

    def bibliography_section(self) -> None:
        self.structural("СПИСОК ВИКОРИСТАНИХ ДЖЕРЕЛ")
        unused = [k for k in self.bibliography if k not in self.cited]
        if unused:
            raise ValueError(f"Bibliography entries never cited: {unused}")
        for key, number in sorted(self.bib_number.items(), key=lambda kv: kv[1]):
            self._rich(self.doc.add_paragraph(), f"{number}. {self.bibliography[key]}")

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.doc.save(str(path))
        return path
