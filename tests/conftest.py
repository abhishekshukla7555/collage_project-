import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
import db  # noqa: E402
import rag  # noqa: E402


@pytest.fixture
def fresh_db(tmp_path, monkeypatch):
    """Har test ko apna naya khaali database."""
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "test.db"))
    rag._index_cache.update({"signature": None, "index": None})
    db.init_db()
    return tmp_path
