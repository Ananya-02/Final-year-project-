"""Partial ZIP download with a fake server. No network."""
from pathlib import Path
import importlib.util
import io
import sys
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from is_mlph.data.remote_zip import HttpRangeFile, open_remote  # noqa: E402

spec = importlib.util.spec_from_file_location("download_disc21", ROOT / "scripts" / "download_disc21.py")
dd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dd)


class Reply:
    def __init__(self, status, headers, body=b""):
        self.status_code, self.headers, self._body, self.body_was_read = status, headers, body, False

    @property
    def content(self):
        self.body_was_read = True
        return self._body

    def raise_for_status(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class Server:
    """Serves one file. With ranges=False it ignores Range and offers the whole file with status 200."""

    def __init__(self, data, ranges=True):
        self.data, self.ranges, self.sent, self.replies = data, ranges, 0, []

    def head(self, url, timeout):
        return Reply(200, {"Content-Length": str(len(self.data))})

    def get(self, url, headers, timeout, stream):
        assert stream
        if self.ranges:
            first, last = map(int, headers["Range"].removeprefix("bytes=").split("-"))
            body = self.data[first:last + 1]
            reply = Reply(206, {"Content-Length": str(len(body))}, body)
            self.sent += len(body)
        else:
            reply = Reply(200, {"Content-Length": str(len(self.data))}, self.data)
        self.replies.append(reply)
        return reply


def make_zip(count=40, size=20_000):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for i in range(count):
            z.writestr(f"refs/R{i:03d}.jpg", bytes([i]) * size)
    return buf.getvalue()


def test_one_member_is_read_without_the_whole_file():
    data = make_zip()
    server = Server(data)
    with zipfile.ZipFile(open_remote("u", server, buffer_size=8192)) as z:
        assert z.read("refs/R007.jpg") == bytes([7]) * 20_000
    assert server.sent < len(data) / 5


def test_a_server_that_ignores_ranges_is_refused_before_the_body_is_read():
    server = Server(make_zip(), ranges=False)
    with pytest.raises(PermissionError, match="206"):
        HttpRangeFile("u", server).read(100)
    assert not server.replies[0].body_was_read


def test_seek_and_end_of_file():
    f = HttpRangeFile("u", Server(b"0123456789"))
    f.seek(-3, io.SEEK_END)
    assert f.read(10) == b"789" and f.read(10) == b""
    with pytest.raises(ValueError):
        f.seek(-1)


def test_only_the_file_name_is_kept_and_duplicates_are_refused():
    out = dd.image_members(["a/../../evil.jpg", "..\\up.png", "a/", "notes.txt"])
    assert set(out) == {"evil.jpg", "up.png"}
    with pytest.raises(ValueError, match="share the file name"):
        dd.image_members(["a/x.jpg", "b/x.jpg"])


def test_selection_is_repeatable_and_ignores_the_zip_order():
    names = [f"R{i}.jpg" for i in range(50)]
    a = dd.select({n: n for n in names}, 10, seed=1)
    b = dd.select({n: n for n in reversed(names)}, 10, seed=1)
    assert a == b and len(set(a)) == 10


def test_estimate_limits():
    assert dd.estimate_problem(20, 4_000_000, 20, 3000, max_hours=6, max_gb=3) == ""
    assert dd.estimate_problem(20, 100_000_000, 20, 3000, max_hours=6, max_gb=3)   # 15 GB
    assert dd.estimate_problem(2000, 4_000_000, 20, 3000, max_hours=6, max_gb=3)   # 83 hours
