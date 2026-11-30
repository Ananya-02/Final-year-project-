"""Offline tests for the SAGI-D downloader: size limit, failure stop and resume. No network."""
from pathlib import Path
import importlib.util

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_sagid.py"


@pytest.fixture()
def mod(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("download_sagid", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.setattr(m, "BASE", tmp_path)
    monkeypatch.setattr(m, "FILES_ROOT", tmp_path / "raw" / "files")
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    monkeypatch.setitem(m.SAGID, "workers", 1)
    return m


def fake_download(m, calls, size=1000):
    def download(handle, path):
        calls.append(path)
        target = m.FILES_ROOT / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x" * size)
        return str(target)
    return download


def test_stops_at_size_limit_and_counts_existing_files(mod, monkeypatch):
    calls = []
    monkeypatch.setattr(mod.kagglehub, "dataset_download", fake_download(mod, calls))
    monkeypatch.setitem(mod.SAGID, "max_total_gb", 5e-6)  # 5000 bytes
    old = mod.BASE / "raw" / "old.bin"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"x" * 2000)
    dl = mod.Downloader()
    dl.run([f"{i}.jpg" for i in range(20)])
    assert dl.existing_bytes == 2000
    assert dl.hit_size_limit and dl.stop.is_set()
    assert len(calls) == 3  # 2000 + 3 * 1000 = 5000


def test_resume_skips_finished_files(mod, monkeypatch):
    calls = []
    monkeypatch.setattr(mod.kagglehub, "dataset_download", fake_download(mod, calls))
    paths = [f"{i}.jpg" for i in range(4)]
    mod.Downloader().run(paths)
    second = mod.Downloader()
    second.run(paths)
    assert len(calls) == 4
    assert second.skipped == 4 and second.done == 0


def test_stops_after_repeated_failures(mod, monkeypatch):
    def refuse(handle, path):
        raise RuntimeError("refused")

    monkeypatch.setattr(mod.kagglehub, "dataset_download", refuse)
    monkeypatch.setitem(mod.SAGID, "max_consecutive_failures", 3)
    dl = mod.Downloader()
    dl.run([f"{i}.jpg" for i in range(20)])
    assert dl.stop.is_set() and not dl.hit_size_limit
    assert len(dl.failed) == 3
