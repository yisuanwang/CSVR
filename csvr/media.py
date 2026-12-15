"""Frame-aligned, bounded-memory I/O for prerecorded and arriving RGB frames."""

from collections import deque
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
import time

import av
import numpy as np
from PIL import Image

FPS = 24


def read_guide(path, limit=None, timeout=60):
    """Yield 24 Hz frames. A live producer publishes frame_NNNNNN.jpg by atomic rename."""
    if path.is_dir():
        if limit is None:
            raise ValueError("A frame directory requires --frames")
        for index in range(limit):
            frame = path / f"frame_{index:06d}.jpg"
            deadline = time.monotonic() + timeout
            while not frame.is_file():
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for {frame.name}")
                time.sleep(0.01)
            with Image.open(frame) as source:
                yield np.array(source.convert("RGB"))
    else:
        with av.open(str(path)) as media:
            stream = media.streams.video[0]
            if stream.average_rate != FPS:
                raise ValueError(f"Expected a {FPS} fps guide, received {stream.average_rate}")
            for frame in islice(media.decode(stream), limit):
                yield frame.to_ndarray(format="rgb24")


def windows(frames):
    """For each arrival, return the causal encoder window and number of valid new frames."""
    frames = iter(frames)
    history = deque(maxlen=17)
    count = 9
    for_first = True
    while True:
        new = list(islice(frames, count))
        if not new:
            return
        valid = len(new)
        if valid < count:
            new.extend([new[-1]] * (count - valid))
        window = list(history) + new
        yield window, valid
        history.extend(new)
        if valid < count:
            return
        if for_first:
            count = 16
            for_first = False


@contextmanager
def mp4_writer(path, width, height):
    """Publish a playable file only after the encoder closes successfully."""
    path = Path(path)
    working = path.with_suffix(".partial.mp4")
    try:
        with av.open(str(working), "w") as container:
            stream = container.add_stream("libx264", rate=FPS)
            stream.width, stream.height = width, height
            stream.pix_fmt = "yuv420p"
            stream.codec_context.thread_count = 2
            stream.options = {"crf": "17", "preset": "fast", "bf": "0"}

            def write(frames):
                for pixels in frames:
                    for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                        container.mux(packet)

            yield write
            for packet in stream.encode():
                container.mux(packet)
        working.replace(path)
    finally:
        working.unlink(missing_ok=True)
