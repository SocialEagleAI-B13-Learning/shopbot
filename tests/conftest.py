"""Shared test fixtures: every test gets its own fresh store.xlsx, with the date frozen."""
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

TEST_DAY = "2026-12-09"          # a Wednesday; demo orders are placed relative to this


@pytest.fixture(scope="session")
def seeded_template(tmp_path_factory) -> Path:
    from seed_store import seed
    from datetime import date
    path = tmp_path_factory.mktemp("tpl") / "store.xlsx"
    seed(path, date.fromisoformat(TEST_DAY))
    return path


@pytest.fixture
def store_path(seeded_template, tmp_path, monkeypatch) -> Path:
    monkeypatch.setenv("SHOPBOT_TODAY", TEST_DAY)
    path = tmp_path / "store.xlsx"
    shutil.copy(seeded_template, path)
    return path


@pytest.fixture
def store(store_path):
    from app.store import Store
    return Store(store_path)


@pytest.fixture
def customer() -> dict:
    return {"name": "Test Buyer", "email": "buyer@example.com", "phone": "9876500000",
            "city": "Chennai", "address": "1 Anna Salai", "pincode": "600002"}
