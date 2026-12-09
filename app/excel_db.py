"""Tiny "database" on top of an Excel workbook.

- Every sheet is a table: row 1 = column names, each next row = one record (a dict).
- A file lock stops two requests from writing at the same time.
- Saves go to a temp file first, then replace store.xlsx, so a crash never corrupts it.
- If you have store.xlsx open in Excel, Windows blocks the save -> StoreBusyError.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from filelock import FileLock, Timeout
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.worksheet import Worksheet

HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
HEADER_FONT = Font(bold=True, color="FFFFFF")


class StoreBusyError(RuntimeError):
    """The Excel file is locked (open in Excel, or another write is running)."""


class ExcelDB:
    def __init__(self, path: Path | str, lock_timeout: float = 10.0):
        self.path = Path(path)
        self.lock = FileLock(str(self.path) + ".lock", timeout=lock_timeout)

    # ------------------------------------------------------------ open / save
    @contextmanager
    def session(self, write: bool = False) -> Iterator["DBSession"]:
        """with db.session(write=True) as s: ...   (saved automatically at the end)"""
        if not self.path.exists():
            raise FileNotFoundError(f"{self.path} not found - run: python scripts/seed_store.py")
        try:
            with self.lock:
                wb = load_workbook(self.path)
                s = DBSession(wb)
                yield s
                if write and s.dirty:
                    self._atomic_save(wb)
        except Timeout as exc:
            raise StoreBusyError("The store is busy, please try again in a moment") from exc

    def _atomic_save(self, wb: Workbook) -> None:
        tmp = self.path.with_suffix(".tmp.xlsx")
        wb.save(tmp)
        try:
            os.replace(tmp, self.path)
        except PermissionError as exc:
            tmp.unlink(missing_ok=True)
            raise StoreBusyError(
                f"Cannot save {self.path.name} - close it in Excel and try again") from exc

    # ------------------------------------------------------------ create
    @staticmethod
    def create(path: Path | str, tables: dict[str, list[str]],
               rows: dict[str, list[dict]] | None = None) -> None:
        """Create a new workbook with styled headers and optional starting rows."""
        wb = Workbook()
        wb.remove(wb.active)
        for name, columns in tables.items():
            ws = wb.create_sheet(name)
            ws.append(columns)
            for cell in ws[1]:
                cell.fill, cell.font = HEADER_FILL, HEADER_FONT
                cell.alignment = Alignment(horizontal="center")
            ws.freeze_panes = "A2"
            for row in (rows or {}).get(name, []):
                ws.append([row.get(c, "") for c in columns])
            for i, col in enumerate(columns, start=1):
                width = max([len(str(col))] + [len(str(r.get(col, ""))) for r in (rows or {}).get(name, [])])
                ws.column_dimensions[ws.cell(1, i).column_letter].width = min(max(width + 2, 10), 45)
            ws.auto_filter.ref = ws.dimensions
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        wb.save(path)


class DBSession:
    """Read/write rows of one open workbook."""

    def __init__(self, wb: Workbook):
        self.wb = wb
        self.dirty = False

    def _ws(self, table: str) -> Worksheet:
        if table not in self.wb.sheetnames:
            raise KeyError(f"Sheet '{table}' not found in store")
        return self.wb[table]

    def columns(self, table: str) -> list[str]:
        return [c.value for c in self._ws(table)[1]]

    def all(self, table: str) -> list[dict[str, Any]]:
        ws = self._ws(table)
        cols = self.columns(table)
        out = []
        for idx, values in enumerate(ws.iter_rows(min_row=2, values_only=True), start=2):
            if all(v in (None, "") for v in values):
                continue
            rec = {c: ("" if v is None else v) for c, v in zip(cols, values)}
            rec["_row"] = idx
            out.append(rec)
        return out

    def find(self, table: str, **where: Any) -> list[dict[str, Any]]:
        def match(r: dict) -> bool:
            return all(str(r.get(k, "")).strip().lower() == str(v).strip().lower() for k, v in where.items())
        return [r for r in self.all(table) if match(r)]

    def first(self, table: str, **where: Any) -> dict[str, Any] | None:
        rows = self.find(table, **where)
        return rows[0] if rows else None

    def insert(self, table: str, record: dict[str, Any]) -> None:
        ws = self._ws(table)
        ws.append([record.get(c, "") for c in self.columns(table)])
        self.dirty = True

    def update(self, table: str, row: int, changes: dict[str, Any]) -> None:
        ws = self._ws(table)
        cols = self.columns(table)
        for key, value in changes.items():
            if key not in cols:
                raise KeyError(f"Column '{key}' not in sheet '{table}'")
            ws.cell(row=row, column=cols.index(key) + 1, value=value)
        self.dirty = True

    def delete(self, table: str, row: int) -> None:
        self._ws(table).delete_rows(row, 1)
        self.dirty = True
