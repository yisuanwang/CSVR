"""Stream coarse RGB and an appearance anchor through the CSVR causal renderer."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import count
import json
from pathlib import Path
from shutil import copyfile
from statistics import median
import time


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--weights", required=True, type=Path, help="Directory containing the split LTX-2.5 files"
    )
    cli.add_argument("--adapter", required=True, type=Path, help="CSVR causal task adapter")
    cli.add_argument("--guide", required=True, type=Path, help="24 fps video or live JPEG directory")
    cli.add_argument(
        "--anchor", required=True, type=Path, help="Appearance reference for the first guide frame"
    )
    cli.add_argument("--prompt-file", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path, help="New output directory")
    cli.add_argument("--frames", type=int, help="Maximum video frames or exact live frame count")
    cli.add_argument("--timeout", type=float, default=60, help="Seconds to wait for each arriving JPEG")
    cli.add_argument("--width", type=int, default=960)
    cli.add_argument("--height", type=int, default=544)
    cli.add_argument("--device", default="cuda:0", help="Denoiser CUDA device")
    cli.add_argument("--codec-device", help="Separate encoder/decoder CUDA device for pipelining")
    cli.add_argument("--precision", choices=("bf16", "fp8"), default="bf16")
    cli.add_argument(
        "--tae-weights", type=Path, help="Optional taeltx2_3_wide.pth for cached video decoding"
    )
    cli.add_argument("--steps", type=int, choices=(2, 3, 4), default=3)
    cli.add_argument(
        "--window", type=int, default=5, help="History window in chunks, including the current chunk"
    )
    cli.add_argument("--sink", type=int, default=2, help="Number of pinned prefix chunks")
    cli.add_argument("--unit-priority", action="store_true", help="Run the unit reference-weight ablation")
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument(
        "--warmup-chunks", type=int, default=2, help="Completed chunks to exclude from cadence"
    )
    return cli


def run(args):
    import torch
    from .media import read_guide, windows, mp4_writer
    from .model import Renderer, require

    for size in (args.height, args.width):
        if size < 32 or size % 32:
            raise ValueError("Width and height must be positive multiples of 32")
    if args.frames is not None and args.frames < 1:
        raise ValueError("--frames must be positive")
    if args.timeout <= 0 or args.warmup_chunks < 1 or args.window < 1 or args.sink < 0:
        raise ValueError("Invalid timeout, warmup, history window or sink size")
    for path in (args.anchor, args.prompt_file, args.adapter):
        require(path)
    if args.tae_weights:
        require(args.tae_weights)
    if not args.guide.exists() or (args.guide.is_dir() and args.frames is None):
        raise ValueError("Supply an existing video, or a frame directory with --frames")
    devices = [torch.device(name) for name in (args.device, args.codec_device or args.device)]
    if any(d.type != "cuda" or d.index is None or d.index >= torch.cuda.device_count() for d in devices):
        raise ValueError("Pass available explicit CUDA devices, such as cuda:0")
    if args.precision == "fp8" and torch.cuda.get_device_capability(devices[0])[0] < 9:
        raise ValueError("Row-scaled FP8 requires Hopper or newer")
    torch.cuda.set_device(devices[0])
    args.out.mkdir(parents=True, exist_ok=False)
    begun = time.monotonic()
    copyfile(Path(__file__).with_name("player.html"), args.out / "index.html")
    renderer = Renderer(args)
    (args.out / "ready").touch(exist_ok=False)
    guide = read_guide(args.guide, args.frames, args.timeout)
    chunks = windows(guide)
    published = []
    counts = []

    def encode_next():
        chunk = next(chunks, None)
        if chunk is None:
            return None
        frames, valid = chunk
        return renderer.encode(frames), valid

    def publish(block, latent, valid, write_video):
        frames = renderer.decode(latent, block == 0)[:valid]
        with mp4_writer(args.out / f"chunk_{block:04d}.mp4", args.width, args.height) as write_chunk:
            write_chunk(frames)
        published.append(time.monotonic() - begun)
        counts.append(valid)
        write_video(frames)
        print(f"Chunk {block} published, {valid} frames", flush=True)

    try:
        with mp4_writer(args.out / "video.mp4", args.width, args.height) as write_video:
            if devices[0] == devices[1]:
                for block in count():
                    item = encode_next()
                    if item is None:
                        break
                    reference, valid = item
                    publish(block, renderer.generate(block, reference), valid, write_video)
            else:
                # One outstanding guide and at most two decoded-output jobs. FIFO preserves video order.
                with ThreadPoolExecutor(1) as encoding, ThreadPoolExecutor(1) as decoding:
                    pending = deque()
                    upcoming = encoding.submit(encode_next)
                    for block in count():
                        item = upcoming.result()
                        if item is None:
                            break
                        upcoming = encoding.submit(encode_next)
                        reference, valid = item
                        if len(pending) == 2:
                            pending.popleft().result()
                        latent = renderer.generate(block, reference)
                        pending.append(decoding.submit(publish, block, latent, valid, write_video))
                    for work in pending:
                        work.result()
            if not counts:
                raise ValueError("The guide contains no video frames")
    finally:
        guide.close()
    start = args.warmup_chunks
    gaps = [published[i] - published[i - 1] for i in range(start, len(published))]
    summary = {
        "frames": sum(counts),
        "fps_timebase": 24,
        "width": args.width,
        "height": args.height,
        "seed": args.seed,
        "steps": args.steps,
        "reference_copies": renderer.priority,
        "window": args.window,
        "sink": args.sink,
        "precision": args.precision,
        "adapter": args.adapter.name,
        "decoder": "tae_cached" if args.tae_weights else "ltx_diffusion_vae",
        "devices": [str(d) for d in devices],
        "gpu_models": [torch.cuda.get_device_name(d) for d in devices],
        "chunk_frames": counts,
        "chunk_published_s_since_launch": published,
        "warmup_chunks": start,
        "median_hot_publish_interval_ms": 1000 * median(gaps) if gaps else None,
        "hot_published_frames_per_second": sum(counts[start:]) / sum(gaps) if gaps else None,
    }
    (args.out / "run.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    run(parser().parse_args())


if __name__ == "__main__":
    main()
