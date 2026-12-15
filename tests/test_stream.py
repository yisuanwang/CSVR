"""Checks for the boundaries where frame counts and conditioning can silently drift."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from csvr.media import read_guide, windows


class FrameAlignment(unittest.TestCase):
    def test_arrivals_and_padding(self):
        blocks = list(windows(range(35)))
        self.assertEqual([n for _, n in blocks], [9, 16, 10])
        self.assertEqual(blocks[0][0], list(range(9)))
        self.assertEqual(blocks[1][0], list(range(25)))
        self.assertEqual(blocks[2][0], list(range(8, 35)) + [34] * 6)
        self.assertEqual(list(windows([])), [])

    def test_no_future_reads(self):
        seen = []

        def frames():
            for frame in range(50):
                seen.append(frame)
                yield frame

        chunks = windows(frames())
        next(chunks)
        self.assertEqual(seen[-1], 8)
        next(chunks)
        self.assertEqual(seen[-1], 24)

    def test_timeout_and_frame_stream(self):
        from PIL import Image

        with TemporaryDirectory() as temp:
            folder = Path(temp)
            Image.fromarray(np.full((8, 12, 3), 64, dtype=np.uint8)).save(folder / "frame_000000.jpg")
            source = read_guide(folder, 2, 0.02)
            self.assertEqual(next(source).shape, (8, 12, 3))
            with self.assertRaises(TimeoutError):
                next(source)


if __name__ == "__main__":
    unittest.main()
