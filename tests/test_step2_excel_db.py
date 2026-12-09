"""Step 2: the Excel data layer and the seed script."""
import pytest

from app.excel_db import ExcelDB, StoreBusyError
from app.schema import TABLES


def test_seed_creates_all_sheets(store_path):
    from openpyxl import load_workbook
    assert load_workbook(store_path).sheetnames == list(TABLES)


@pytest.mark.parametrize("table", list(TABLES))
def test_headers_match_schema(store_path, table):
    with ExcelDB(store_path).session() as s:
        assert s.columns(table) == TABLES[table]


def test_seed_counts(store_path):
    with ExcelDB(store_path).session() as s:
        assert len(s.all("Products")) == 169
        assert len(s.all("Orders")) == 16
        assert len(s.all("Customers")) == 8
        assert s.all("Cart") == []


def test_skus_unique(store_path):
    with ExcelDB(store_path).session() as s:
        skus = [p["sku"] for p in s.all("Products")]
    assert len(skus) == len(set(skus))


def test_no_full_card_numbers_in_seed(store_path):
    with ExcelDB(store_path).session() as s:
        for o in s.all("Orders"):
            assert o["card_last4"] == "" or o["card_last4"].startswith("XXXX-")


def test_seed_refuses_overwrite(seeded_template):
    from datetime import date
    from seed_store import seed
    with pytest.raises(FileExistsError):
        seed(seeded_template, date(2026, 12, 9))


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        with ExcelDB(tmp_path / "nope.xlsx").session():
            pass


def test_read_session_does_not_save(store_path):
    before = store_path.stat().st_mtime_ns
    with ExcelDB(store_path).session() as s:
        s.all("Products")
    assert store_path.stat().st_mtime_ns == before


def test_insert_update_delete(store_path):
    db = ExcelDB(store_path)
    with db.session(write=True) as s:
        s.insert("Cart", {"session_id": "z", "sku": "TS01-L", "qty": 1})
    with db.session(write=True) as s:
        row = s.first("Cart", session_id="z")
        s.update("Cart", row["_row"], {"qty": 4})
    with db.session() as s:
        assert s.first("Cart", session_id="z")["qty"] == 4
    with db.session(write=True) as s:
        s.delete("Cart", s.first("Cart", session_id="z")["_row"])
    with db.session() as s:
        assert s.first("Cart", session_id="z") is None


def test_update_unknown_column(store_path):
    with ExcelDB(store_path).session(write=True) as s:
        with pytest.raises(KeyError):
            s.update("Cart", 2, {"nope": 1})


def test_lock_timeout_raises_busy(store_path):
    db = ExcelDB(store_path, lock_timeout=0.1)
    with db.lock:
        with pytest.raises(StoreBusyError):
            with ExcelDB(store_path, lock_timeout=0.1).session():
                pass


def test_save_blocked_raises_busy(store_path, monkeypatch):
    import app.excel_db as mod

    def blocked(*_a, **_k):
        raise PermissionError("file open in Excel")

    monkeypatch.setattr(mod.os, "replace", blocked)
    with pytest.raises(StoreBusyError) as e:
        with ExcelDB(store_path).session(write=True) as s:
            s.insert("Cart", {"session_id": "q"})
    assert "close it in Excel" in str(e.value)
    assert not store_path.with_suffix(".tmp.xlsx").exists()
