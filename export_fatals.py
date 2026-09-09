"""Export every row of Crash Summaries, regardless of Excel's saved filters."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import tempfile
from datetime import date, datetime, time
from pathlib import Path
from zipfile import BadZipFile

from openpyxl import load_workbook
from openpyxl.utils.cell import range_boundaries
from openpyxl.utils.exceptions import InvalidFileException

SHEET_NAME = "Crash Summaries"
REQUIRED_COLUMNS = {"Date", "Fatal Crash", "Fatal Persons"}
EXPORT_VERSION = 1


def _csv_value(value: object) -> object:
    if isinstance(value, (datetime, date)):
        # Match the existing Excel CSV's month/day/year dates.
        result = f"{value.month}/{value.day}/{value.year}"
        if isinstance(value, datetime) and value.time() != time():
            result += value.strftime(" %H:%M:%S")
        return result
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    return value


def _summary_rows(workbook_bytes: bytes) -> list[list[object]]:
    # Reading rows directly includes filtered and manually hidden rows.
    workbook = load_workbook(io.BytesIO(workbook_bytes), data_only=False)
    cached_workbook = None
    try:
        if SHEET_NAME not in workbook.sheetnames:
            raise ValueError(f'The workbook must contain a "{SHEET_NAME}" worksheet.')
        sheet = workbook[SHEET_NAME]
        tables = [
            table for table in sheet.tables.values()
            if REQUIRED_COLUMNS.issubset(column.name for column in table.tableColumns)
        ]
        if len(tables) > 1:
            raise ValueError(f'Multiple crash tables were found in "{SHEET_NAME}".')
        table = tables[0] if tables else None
        if table:
            min_col, min_row, max_col, max_row = range_boundaries(table.ref)
            if table.headerRowCount != 1 or (table.totalsRowCount or 0) > 1:
                raise ValueError("The crash table must have one header and at most one totals row.")
        else:
            min_col, min_row, max_col, max_row = 1, 1, sheet.max_column, sheet.max_row
        cells = list(sheet.iter_rows(
            min_row=min_row, max_row=max_row, min_col=min_col, max_col=max_col,
        ))
        rows = [[cell.value for cell in row] for row in cells]
        if not rows or not REQUIRED_COLUMNS.issubset(rows[0]):
            raise ValueError("Crash Summaries is missing Date, Fatal Crash, or Fatal Persons.")
        has_totals = bool(table and table.totalsRowCount)
        data_end = len(rows) - int(has_totals)

        # Excel saves formula results in the file. Read those results for any
        # data formulas; table totals are recalculated below to ignore filters.
        formula_cells = [
            (row_index, col_index, cell)
            for row_index, row in enumerate(cells[:data_end])
            for col_index, cell in enumerate(row)
            if cell.data_type == "f"
        ]
        if formula_cells:
            cached_workbook = load_workbook(io.BytesIO(workbook_bytes), data_only=True)
            cached_sheet = cached_workbook[SHEET_NAME]
            for row_index, col_index, cell in formula_cells:
                cached = cached_sheet[cell.coordinate]
                if cached.value is None or cached.data_type == "e":
                    raise ValueError(
                        f"{SHEET_NAME}!{cell.coordinate} has no usable formula result. "
                        "Recalculate and save the workbook in Excel first."
                    )
                rows[row_index][col_index] = cached.value
        for row in cells[:data_end]:
            for cell in row:
                if cell.data_type == "e":
                    raise ValueError(f"{SHEET_NAME}!{cell.coordinate} contains {cell.value}.")

        data_rows = rows[1:data_end]
        if not any(any(value is not None for value in row) for row in data_rows):
            raise ValueError("Crash Summaries contains no data rows.")
        if has_totals:
            for index, column in enumerate(table.tableColumns):
                function = column.totalsRowFunction
                values = [row[index] for row in data_rows if row[index] not in (None, "")]
                if function == "sum":
                    rows[-1][index] = sum(
                        value for value in values
                        if isinstance(value, (int, float)) and not isinstance(value, bool)
                    )
                elif function == "count":
                    rows[-1][index] = len(values)
                elif function is not None or cells[-1][index].data_type == "f":
                    raise ValueError(
                        f"Unsupported total for {column.name}: {function or 'custom formula'}."
                    )
        return rows
    finally:
        workbook.close()
        if cached_workbook is not None:
            cached_workbook.close()


def _atomic_write(path: Path, content: bytes) -> None:
    """Replace the destination only after its complete contents are written."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as output:
            temporary = Path(output.name)
            output.write(content)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def export_fatals_csv(
    workbook_path: Path | str,
    csv_path: Path | str | None = None,
    *,
    force: bool = False,
) -> Path:
    """Refresh the CSV if the workbook or generated CSV contents have changed.

    Content hashes detect replacement workbooks even when copying preserves an
    older timestamp. The previous CSV survives validation/read/write failures.
    """
    source = Path(workbook_path).resolve()
    destination = Path(csv_path).resolve() if csv_path else source.with_suffix(".csv")
    if source == destination or destination.suffix.lower() != ".csv":
        raise ValueError("The output must be a separate .csv file.")
    state_path = destination.with_name(f".{destination.name}.export.json")
    workbook_bytes = source.read_bytes()
    source_hash = hashlib.sha256(workbook_bytes).hexdigest()
    if not force and destination.is_file() and state_path.is_file():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if (
                isinstance(state, dict)
                and state.get("version") == EXPORT_VERSION
                and state.get("source_sha256") == source_hash
                and state.get("csv_sha256") == hashlib.sha256(destination.read_bytes()).hexdigest()
            ):
                return destination
        except (OSError, ValueError):
            pass  # Missing or damaged bookkeeping simply triggers a new export.
    try:
        rows = _summary_rows(workbook_bytes)
    except (BadZipFile, InvalidFileException, KeyError) as exc:
        raise ValueError(f"Cannot read {source.name}. Finish copying/saving the workbook and retry.") from exc
    csv_buffer = io.StringIO(newline="")
    writer = csv.writer(csv_buffer)
    writer.writerows([_csv_value(value) for value in row] for row in rows)
    # UTF-8 with a BOM opens correctly in Excel and preserves all punctuation.
    csv_bytes = csv_buffer.getvalue().encode("utf-8-sig")
    if hashlib.sha256(source.read_bytes()).hexdigest() != source_hash:
        raise ValueError(f"{source.name} changed during export. Finish saving/copying it and retry.")
    _atomic_write(destination, csv_bytes)
    state = {
        "version": EXPORT_VERSION,
        "source_sha256": source_hash,
        "csv_sha256": hashlib.sha256(csv_bytes).hexdigest(),
    }
    try:
        _atomic_write(state_path, (json.dumps(state, indent=2) + "\n").encode("utf-8"))
    except OSError:
        # A valid CSV is still usable; the next run can regenerate bookkeeping.
        pass
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", nargs="?", type=Path, default=Path(__file__).with_name("Fatals.xlsx"))
    parser.add_argument("--output", type=Path, help="Defaults to the workbook's name with a .csv extension.")
    parser.add_argument("--force", action="store_true", help="Export even if the source is unchanged.")
    args = parser.parse_args()
    try:
        destination = export_fatals_csv(args.workbook, args.output, force=args.force)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Export failed: {exc}\n")
    print(f"CSV is up to date: {destination}")


if __name__ == "__main__":
    main()
