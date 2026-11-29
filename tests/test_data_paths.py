from pathlib import Path

from data_paths import get_data_root


def test_data_root_uses_configured_location(tmp_path, monkeypatch):
    monkeypatch.setenv("FALCON_DATA_DIR", str(tmp_path))
    assert get_data_root() == tmp_path


def test_data_root_defaults_to_repository_data(monkeypatch):
    monkeypatch.delenv("FALCON_DATA_DIR", raising=False)
    repository_root = Path(__file__).resolve().parents[1]
    assert get_data_root() == repository_root / "data"
