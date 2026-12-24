"""Bounded HTTP range reader for installations using a custom Requests CA."""

import io
import re

import requests


class RangeReader(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        self.position = 0
        self.size = None
        self.blocks = {}
        self.session = requests.Session()
        self._block(0, 16384)

    def close(self):
        self.session.close()
        super().close()

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset, whence=0):
        self.position = [0, self.position, self.size][whence] + offset
        if self.position < 0:
            raise OSError("Invalid byte offset.")
        return self.position

    def _block(self, start, count):
        if sum(map(len, self.blocks.values())) + count > 25 * 1024 * 1024:
            raise OSError("Window exceeds transfer limit.")
        end = start + count - 1
        with self.session.get(
            self.url,
            headers={"Range": f"bytes={start}-{end}"},
            stream=True,
            timeout=(6, 20),
        ) as response:
            header = response.headers.get("Content-Range", "")
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", header)
            if response.status_code != 206 or not match:
                raise OSError("Missing terrain byte range.")
            first, last, size = map(int, match.groups())
            if (
                first != start
                or last != min(end, size - 1)
                or self.size not in (None, size)
            ):
                raise OSError("Inconsistent terrain byte range.")
            data = response.raw.read(count + 1)
            if len(data) != last - first + 1:
                raise OSError("Incomplete terrain byte range.")
            self.size = size
            self.blocks[start] = data
            return data

    def read(self, n=-1):
        end = self.size if n < 0 else min(self.position + n, self.size)
        pieces = []
        while self.position < end:
            for start, chunk in self.blocks.items():
                if start <= self.position < start + len(chunk):
                    piece = chunk[self.position - start : end - start]
                    break
            else:
                piece = self._block(
                    self.position, min(1024 * 1024, max(65536, end - self.position))
                )[: end - self.position]
            self.position += len(piece)
            pieces.append(piece)
        return b"".join(pieces)


def tile_opener(url):
    def open_tile(path, mode="rb"):
        if not str(path).endswith(url.rsplit("/", 1)[1]):
            raise FileNotFoundError(path)
        return RangeReader(url)

    return open_tile
