from __future__ import annotations

import csv
import io
import os
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch
from xml.sax.saxutils import escape
from zipfile import ZipFile

from export_fatals import export_fatals_csv


def workbook_fixture(*, persons=2, sheet_name="Crash Summaries", total_function="sum"):
    """Small OOXML fixture with an active filter and incorrect cached totals."""
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    package_rel = "http://schemas.openxmlformats.org/package/2006/relationships"

    def text_cell(address, value):
        return f'<c r="{address}" t="inlineStr"><is><t>{escape(value)}</t></is></c>'

    headers = ["Date", "Description", "Fatal Crash", "Fatal Persons"]
    header_cells = "".join(text_cell(f"{letter}1", value) for letter, value in zip("ABCD", headers))
    excel_date = (date(2026, 8, 11) - date(1899, 12, 30)).days
    parts = {
        "[Content_Types].xml": '''<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
          <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
          <Default Extension="xml" ContentType="application/xml"/>
          <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
          <Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
          <Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>
          <Override PartName="/xl/tables/table1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.table+xml"/>
        </Types>''',
        "_rels/.rels": f'<Relationships xmlns="{package_rel}"><Relationship Id="rId1" Type="{rel}/officeDocument" Target="xl/workbook.xml"/></Relationships>',
        "xl/workbook.xml": f'<workbook xmlns="{ns}" xmlns:r="{rel}"><sheets><sheet name="{sheet_name}" sheetId="1" r:id="rId1"/></sheets></workbook>',
        "xl/_rels/workbook.xml.rels": f'<Relationships xmlns="{package_rel}"><Relationship Id="rId1" Type="{rel}/worksheet" Target="worksheets/sheet1.xml"/><Relationship Id="rId2" Type="{rel}/styles" Target="styles.xml"/></Relationships>',
        "xl/styles.xml": f'''<styleSheet xmlns="{ns}">
          <fonts count="1"><font><sz val="11"/><name val="Calibri"/></font></fonts>
          <fills count="1"><fill><patternFill patternType="none"/></fill></fills>
          <borders count="1"><border/></borders>
          <cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
          <cellXfs count="2"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/><xf numFmtId="14" fontId="0" fillId="0" borderId="0"/></cellXfs>
          <cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>
        </styleSheet>''',
        "xl/worksheets/sheet1.xml": f'''<worksheet xmlns="{ns}" xmlns:r="{rel}">
          <dimension ref="A1:D5"/><sheetData>
            <row r="1">{header_cells}</row>
            <row r="2" hidden="1"><c r="A2" s="1"><v>{excel_date}</v></c>{text_cell('B2', 'Hidden, "quoted" — café')}<c r="C2"><v>1</v></c><c r="D2"><v>{persons}</v></c></row>
            <row r="3"><c r="A3" s="1"><v>{excel_date + 1}</v></c>{text_cell('B3', 'Two\nlines')}<c r="C3"><v>1</v></c><c r="D3"><v>1</v></c></row>
            <row r="4"/>
            <row r="5">{text_cell('A5', 'Total')}<c r="B5"><f>SUBTOTAL(103,Table1[Description])</f><v>1</v></c><c r="C5"><f>SUBTOTAL(109,Table1[Fatal Crash])</f><v>1</v></c><c r="D5"><f>SUBTOTAL(109,Table1[Fatal Persons])</f><v>1</v></c></row>
          </sheetData><tableParts count="1"><tablePart r:id="rId1"/></tableParts>
        </worksheet>''',
        "xl/worksheets/_rels/sheet1.xml.rels": f'<Relationships xmlns="{package_rel}"><Relationship Id="rId1" Type="{rel}/table" Target="../tables/table1.xml"/></Relationships>',
        "xl/tables/table1.xml": f'''<table xmlns="{ns}" id="1" name="Table1" displayName="Table1" ref="A1:D5" totalsRowCount="1">
          <autoFilter ref="A1:D4"><filterColumn colId="3"><filters><filter val="1"/></filters></filterColumn></autoFilter>
          <tableColumns count="4">
            <tableColumn id="1" name="Date" totalsRowLabel="Total"/>
            <tableColumn id="2" name="Description" totalsRowFunction="count"/>
            <tableColumn id="3" name="Fatal Crash" totalsRowFunction="sum"/>
            <tableColumn id="4" name="Fatal Persons" totalsRowFunction="{total_function}"/>
          </tableColumns>
        </table>''',
    }
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, xml in parts.items():
            archive.writestr(name, xml)
    return buffer.getvalue()


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.source = Path(self.directory.name) / "Fatals.xlsx"
        self.destination = self.source.with_suffix(".csv")
        self.source.write_bytes(workbook_fixture())

    def read_csv(self):
        with self.destination.open(encoding="utf-8-sig", newline="") as source:
            return list(csv.reader(source))

    def test_hidden_rows_dates_punctuation_blanks_and_unfiltered_totals(self):
        original = self.source.read_bytes()
        self.assertEqual(export_fatals_csv(self.source), self.destination)
        rows = self.read_csv()
        self.assertEqual(rows, [
            ["Date", "Description", "Fatal Crash", "Fatal Persons"],
            ["8/11/2026", 'Hidden, "quoted" — café', "1", "2"],
            ["8/12/2026", "Two\nlines", "1", "1"],
            ["", "", "", ""],
            ["Total", "2", "2", "3"],
        ])
        self.assertTrue(self.destination.read_bytes().startswith(b"\xef\xbb\xbf"))
        self.assertEqual(self.source.read_bytes(), original)

    def test_unchanged_source_does_not_rewrite_csv(self):
        export_fatals_csv(self.source)
        modified = self.destination.stat().st_mtime_ns
        with patch("export_fatals._summary_rows", side_effect=AssertionError("Unnecessary export")):
            export_fatals_csv(self.source)
        self.assertEqual(self.destination.stat().st_mtime_ns, modified)

    def test_replacement_with_older_timestamp_is_exported(self):
        export_fatals_csv(self.source)
        old_modified = self.source.stat().st_mtime_ns - 10_000_000_000
        self.source.write_bytes(workbook_fixture(persons=4))
        os.utime(self.source, ns=(old_modified, old_modified))
        export_fatals_csv(self.source)
        self.assertEqual(self.read_csv()[-1][-1], "5")

    def test_missing_or_modified_csv_is_regenerated(self):
        export_fatals_csv(self.source)
        self.destination.unlink()
        export_fatals_csv(self.source)
        self.assertEqual(self.read_csv()[-1][-1], "3")
        self.destination.write_text("stale data", encoding="utf-8")
        export_fatals_csv(self.source)
        self.assertEqual(self.read_csv()[-1][-1], "3")

    def test_invalid_workbook_leaves_previous_csv(self):
        export_fatals_csv(self.source)
        previous = self.destination.read_bytes()
        for broken in (b"unfinished copy", workbook_fixture(sheet_name="Wrong Sheet"), workbook_fixture(total_function="custom")):
            with self.subTest(broken_size=len(broken)):
                self.source.write_bytes(broken)
                with self.assertRaises(ValueError):
                    export_fatals_csv(self.source)
                self.assertEqual(self.destination.read_bytes(), previous)

    def test_locked_output_leaves_previous_csv_and_cleans_temporary_file(self):
        export_fatals_csv(self.source)
        previous = self.destination.read_bytes()
        self.source.write_bytes(workbook_fixture(persons=4))
        with patch("export_fatals.os.replace", side_effect=PermissionError("CSV locked")):
            with self.assertRaises(PermissionError):
                export_fatals_csv(self.source)
        self.assertEqual(self.destination.read_bytes(), previous)
        self.assertEqual(list(self.source.parent.glob("*.tmp")), [])

    def test_source_changed_mid_export_leaves_previous_csv(self):
        export_fatals_csv(self.source)
        previous = self.destination.read_bytes()
        from export_fatals import _summary_rows

        def read_then_replace(content):
            rows = _summary_rows(content)
            self.source.write_bytes(workbook_fixture(persons=4))
            return rows

        with patch("export_fatals._summary_rows", side_effect=read_then_replace):
            with self.assertRaisesRegex(ValueError, "changed during export"):
                export_fatals_csv(self.source, force=True)
        self.assertEqual(self.destination.read_bytes(), previous)

    def test_output_cannot_overwrite_workbook(self):
        original = self.source.read_bytes()
        with self.assertRaises(ValueError):
            export_fatals_csv(self.source, self.source)
        self.assertEqual(self.source.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
