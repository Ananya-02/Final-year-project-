"""Read single members of a large remote ZIP with HTTP range requests, without downloading it all."""
import io
import time

import requests

TIMEOUT = (10, 60)


class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file. Any reply other than 206 is refused."""

    def __init__(self, url: str, session=None, tries: int = 3) -> None:
        super().__init__()
        self.url, self.tries, self.pos = url, tries, 0
        self.session = session or requests.Session()
        head = self.session.head(url, timeout=TIMEOUT)
        head.raise_for_status()
        self.size = int(head.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        if base + offset < 0:
            raise ValueError("cannot seek before the start of the file")
        self.pos = base + offset
        return self.pos

    def _fetch(self, first: int, last: int) -> bytes:
        for attempt in range(1, self.tries + 1):
            try:
                # stream=True: the body is not read until the status and the length have been checked
                with self.session.get(self.url, headers={"Range": f"bytes={first}-{last}"},
                                      timeout=TIMEOUT, stream=True) as reply:
                    if reply.status_code != 206:
                        raise PermissionError(f"expected HTTP 206, got {reply.status_code}: range refused")
                    expected = last - first + 1
                    if int(reply.headers.get("Content-Length", expected)) != expected:
                        raise PermissionError("the server offered a different number of bytes")
                    data = reply.content
                if len(data) != expected:
                    raise requests.ConnectionError("the reply was cut short")
                return data
            except (requests.ConnectionError, requests.Timeout):
                if attempt == self.tries:
                    raise
                time.sleep(2 * attempt)
        raise AssertionError("not reached")

    def readinto(self, buffer) -> int:
        want = min(len(buffer), self.size - self.pos)
        if want <= 0:
            return 0
        data = self._fetch(self.pos, self.pos + want - 1)
        buffer[:len(data)] = data
        self.pos += len(data)
        return len(data)


def open_remote(url: str, session=None, buffer_size: int = 1 << 18) -> io.BufferedReader:
    """Buffered, so that many small reads do not become many requests."""
    return io.BufferedReader(HttpRangeFile(url, session), buffer_size)
