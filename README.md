# CSVR

**Code as a World Simulator, Video Models as Real-Time Renderers**

[Project](https://yisuanwang.github.io/CSVR/) · [Paper and appendix](https://yisuanwang.github.io/CSVR/latest.pdf) · [Narrated film](https://yisuanwang.github.io/CSVR/#film) · [Four-player replay](https://yisuanwang.github.io/CSVR/crew/) · [Physical responses](https://yisuanwang.github.io/CSVR/responses/) · [Experiments](https://yisuanwang.github.io/CSVR/experiments.html)

[![Watch two players operate a spillway in the CSVR film](docs/film.jpg)](https://yisuanwang.github.io/CSVR/#film)

Two players lower a bridge. When the deck lands, both can cross. CSVR stores the bridge, its contacts and the player poses in one executable simulation. Each camera renders a shaded coarse RGB guide from that state. A causal LTX-2.5 student turns each guide into video, using a first frame to set the appearance.

**Try the bridge example** · [Source world](examples/gorge/world/) · [RGB guide](examples/gorge/guide.mp4) · [Appearance anchor](examples/gorge/anchor.png) · [Student video](examples/gorge/student.mp4)

**Developer guides** · [Model files](docs/models.md) · [Training](docs/training.md) · [Live multiplayer](docs/multiplayer.md)

## Quick setup

The tabletop simulation, recorded replays and score reproduction run without model weights. Neural rendering requires separately obtained checkpoints. The model inventory lists the expected files and where to place them.

To get the code, examples and project website, run

```sh
git clone --depth 1 https://github.com/yisuanwang/CSVR.git
cd CSVR
```

For a smaller checkout without the project film and replay galleries, use the [sparse checkout instructions](docs/models.md#code-only-checkout).

To preview the site from a full checkout with Node.js 22 or later, run the command below and open [the local page](http://127.0.0.1:8000/). The video chapter controls need a server that supports HTTP range requests.

```sh
npx vite@6.4.3 docs --host 127.0.0.1 --port 8000 --strictPort
```

### Run a physical interaction

From the repository root, install the small simulation package. A headless Linux host needs Mesa OSMesa or a working EGL implementation. Python 3.10 was used for the release checks.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[world]'
csvr-world examples/tabletop/domino.json outputs/push --settle
```

Open `outputs/push/guide.mp4`. The simulator applies a short force to the blue puck at 0.6 s. Contacts determine the motion of six dominoes. `states.jsonl.gz` records body poses, velocities and contacts at the 24 Hz camera timestamps, and `world.xml` is the compiled MuJoCo scene. To run the matched control, remove the command while keeping the world fixed.

```sh
python -c "import json; p=json.load(open('examples/tabletop/domino.json')); p['commands']=[]; print(json.dumps(p))" > outputs/withheld.json
csvr-world outputs/withheld.json outputs/withheld --settle
```

### Render a neural video

Install the pinned LTX packages and obtain the split base files and an authorized CSVR adapter. With those paths set, run the paired example. The guide contains 329 frames (13.71 seconds), from the raised deck through release, landing and the start of the crossing. The first chunk produces nine RGB frames and each subsequent full chunk produces sixteen. [Model installation and weight inventory](docs/models.md)

```sh
csvr-render --weights "$CSVR_BASE" --adapter "$CSVR_ADAPTER" \
  --guide examples/gorge/guide.mp4 --anchor examples/gorge/anchor.png \
  --prompt-file examples/gorge/prompt.txt --out outputs/gorge --steps 3
```

The renderer publishes individual chunk MP4s, a continuous `video.mp4`, a browser player and `run.json`. Use `--tae-weights "$CSVR_TAE" --precision fp8` on Hopper to select the cached decoder and FP8 video projections used for the bundled preview. Use `--codec-device cuda:1` to pipeline encoding and decoding on a second GPU. The default uses one GPU and the LTX video decoder. A fresh output directory identifies each run.

The guide may also be a directory of **arriving** JPEGs. The renderer waits for each frame, encodes the current guide once per chunk, and commits target/reference keys and values on the final denoising step. The three-step profile weights the current reference as four, four and one copy across the three denoising steps. Its cache keeps two pinned chunks and a five-chunk window including the current chunk. [Live capture and observer controls](docs/multiplayer.md)

## What the measurements cover

| Experiment | Result |
| --- | --- |
| Shaded RGB, white mesh and structural proxy | Motion endpoint errors of 0.70, 0.87 and 1.03 pixels respectively, evaluated across six worlds at sites where two simulator renders agree |
| Paced playback on one H800 | The two-step renderer presents 24.01 frames per second with a median frame age of 1.62 seconds |
| Pipelined generation on two H800s | With pre-encoded guides, the renderer delivers 25.45 frames per second |

The bridge video is a recorded three-step replay. The playback measurements above come from separate runs. The four-player examples show synchronized replays from a shared simulation.

### Reproduce the four-player comparisons

```sh
python benchmarks/four_player.py
```

The script reconstructs Tables S160 and S161 from the included counts and measurements using only the Python standard library. [Watch the suit-color intervention](https://yisuanwang.github.io/CSVR/responses/#colors). Two cameras must show the correct suit colors for the same player and time in both the original and color-switched replay. At full chroma, the three-step priority schedule (4, 4, 1) scores 54.3% and (1, 1, 1) scores 9.5%. The comparison is exploratory. It tests how the renderer updates a visible cue while the simulation stays fixed.

Table S161 separates the harbor trial used to select a chroma level, five held-out scene and seed pairs, and a repeat with a fresh seed. In the files, 'pool', 'tide' and 'lift' denote the pool, harbor and high toss. 'soft' denotes 55% chroma and 'vivid' denotes 130%.

### Reproduce the Physics-IQ table

```sh
python benchmarks/physics_iq.py
```

The command recomputes the published Physics-IQ Original scores from all 66 experiment-level rows for each method, aggregated over 198 camera views. It also reports paired 95% intervals from 5,000 resamples of whole experiments. CSVR scores 30.87 and pretrained LTX-2.5 scores 30.08. The paired difference is +0.79 points with an interval from −6.58 to +9.42. The CSV contains the original evaluation measurements. Running the official evaluator on new videos additionally requires its media and evaluation code. [Benchmark](https://physics-iq.github.io/)

## Repository guide

| Path | Contents |
| --- | --- |
| `csvr/worlds/` | Image-and-instruction compiler, typed scene validation and MuJoCo execution |
| `csvr/model.py`, `csvr/cache.py`, `csvr/render.py` | LTX adapter loading, state-prioritized causal attention, staged inference and chunk publication |
| `csvr/decoder.py`, `csvr/fp8.py` | Incremental TAE decoding and optional Hopper row-scaled FP8 projections |
| `csvr/training/` | Paired-video adaptation, causal visibility masks and teacher velocity distillation |
| `examples/gorge/world/` | Browser-playable two-player world, guide capture and source actions |
| `benchmarks/`, `tests/` | Per-scenario score reproduction and focused stream/cache checks |

## Release verification

On one H800 the bundled replay decoded 329 generated frames at 960 × 544. In a separate 41-frame closed-loop check, the controller decoded a generated chunk before issuing each of two commands. The actions reached the world at source frames 9 and 25, and the solver released the bridge at frame 31. A single-pair integration test completed one causal-adaptation update and one teacher-velocity update, and both saved adapters reloaded. The paired tabletop control left the final domino stationary, while the push moved it about 0.24 m.

## License

**The original CSVR code is available solely for non-commercial academic research. Commercial use requires prior written permission from the applicable rights holders.** The repository includes separate terms for third-party code and assets. [CSVR Academic Research License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
