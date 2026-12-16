# CSVR: Code as a World Simulator, Video Models as Real-Time Renderers

[**arXiv 2612.25010**](https://arxiv.org/abs/2612.25010) · [Project page](https://yisuanwang.github.io/CSVR/) · [Hugging Face](https://huggingface.co/yisuanwang/CSVR) · [Download weights](#download-weights) · [Watch the demo (2:44)](https://yisuanwang.github.io/CSVR/#film) · [Main results](#main-results) · [Quick setup](#quick-setup) · [BibTeX](#citation)

[![A drawbridge lowers beside a player. The simulator's coarse RGB view is on the left and the synchronized CSVR video is on the right.](docs/preview.gif)](https://yisuanwang.github.io/CSVR/#film)

**One simulation drives every camera.** When players lower a drawbridge, the simulator tracks the deck, its contacts and each player’s pose. Each camera projects that shared state into a shaded coarse RGB video. A causal LTX-2.5 renderer adds detail using the current guide, the first frame and a short history for that view.

[Bridge source](examples/gorge/world/) · [Coarse RGB](examples/gorge/guide.mp4) · [First frame](examples/gorge/anchor.png) · [Rendered video](examples/gorge/student.mp4) · [Four-player replay](https://yisuanwang.github.io/CSVR/crew/) · [Physical responses](https://yisuanwang.github.io/CSVR/responses/)

## Main results

| Experiment | What we measured | Result |
| --- | --- | --- |
| [Motion fidelity · Table S89](https://yisuanwang.github.io/CSVR/latest.pdf#page=126) | Motion endpoint error across six worlds, at sites where two simulator renders agree. Lower is better. | **0.70 px** with shaded coarse RGB, 0.87 with white mesh and 1.03 with a structural proxy. |
| [WorldDraft · Table S149](https://yisuanwang.github.io/CSVR/latest.pdf#page=176) | How often the true timing ranks first among 15 offsets against a separate render. | **40/48** scenes with Simulation guides and **19/48** with Abstract guides. |
| [Off-screen actions · Table 3](https://yisuanwang.github.io/CSVR/latest.pdf#page=6) | After the camera returns to a shifted viewpoint, a controller must respond correctly to both outcomes using only displayed frames. | **7/8** settings with current RGB, 0/8 with frozen object poses and 8/8 with white mesh. |
| [Live control · Table 2](https://yisuanwang.github.io/CSVR/latest.pdf#page=6) | The controller must issue the correct command within four seconds and the shuttle must then travel at least 0.90 m. | **12/12** trials with early guide priority, 8/12 with uniform weighting and 5/12 with continued priority. EdenLive completed 12/12. |
| [Four players · Table S160](https://yisuanwang.github.io/CSVR/latest.pdf#page=195) | At full chroma, both cameras must show the correct suit color for the same player and time in both the original and color-swapped replays. | **54.3%** with early guide priority (4, 4, 1) versus 9.5% with uniform weighting (1, 1, 1). This is an exploratory cue test. |
| [Physics-IQ Original · Tables S115–S117](https://yisuanwang.github.io/CSVR/latest.pdf#page=149) | Prediction from one image across 66 experiments and 198 views. Higher is better. | **30.87** for CSVR, 30.08 for pretrained LTX-2.5 and 22.48 for EdenLive. The paired 95% interval for the difference from LTX-2.5 includes zero. |

Updating the object pose lets the controller act on changes it missed. Shading helps recover fine motion, while white mesh also conveys the clearance needed to act.

### Rendering speed

| Protocol | Hardware | Measurement |
| --- | --- | --- |
| [Paced browser playback · Table S53](https://yisuanwang.github.io/CSVR/latest.pdf#page=80) | 1 × H800, two denoising steps, 24 FPS input | **24.01 FPS** presented, with a median frame age of **1.62 s** from guide publication. |
| [Pre-encoded guides · Table 1b](https://yisuanwang.github.io/CSVR/latest.pdf#page=6) | 2 × H800, three denoising steps | **25.45 FPS** with pipelined execution versus 14.04 FPS with sequential decoding. This measures throughput with guides already encoded. |

The bridge GIF shows a recorded three-step replay. The timing measurements come from separate runs. [Browse all experiments](https://yisuanwang.github.io/CSVR/experiments.html) · [Reproduce two results without weights](#reproduce-the-results)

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

### Download weights

CSVR uses three rank-32 LoRA adapters. The [model card](https://huggingface.co/yisuanwang/CSVR) explains which one to use for each task. The [LTX-2.5 base files](https://huggingface.co/Lightricks/LTX-2.5) are distributed separately. Use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) from the CSVR repository root. Install it with `python -m pip install "huggingface_hub>=1.0"` if `hf` is missing. If access is restricted, sign in with `hf auth login` using an account that has access to the repository.

**Drawbridge replay** · Download the [step 2,800 adapter](https://huggingface.co/yisuanwang/CSVR/blob/main/lora_weights_step_02800.safetensors) and its [license](https://huggingface.co/yisuanwang/CSVR/blob/main/LICENSE) (about 312 MiB).

```sh
export CSVR_ADAPTERS="$PWD/weights/CSVR"
hf download yisuanwang/CSVR lora_weights_step_02800.safetensors LICENSE \
  --local-dir "$CSVR_ADAPTERS"
export CSVR_ADAPTER="$CSVR_ADAPTERS/lora_weights_step_02800.safetensors"
```

**All three adapters** · The full download (about 937 MiB) includes the [distilled student](https://huggingface.co/yisuanwang/CSVR/blob/main/student_upd_00010.safetensors) and the [training teacher](https://huggingface.co/yisuanwang/CSVR/blob/main/clay2real-gt676-r32.safetensors). Use `sha256sum` to verify all three [SHA-256 checksums](https://huggingface.co/yisuanwang/CSVR/blob/main/SHA256SUMS) on Linux.

```sh
export CSVR_ADAPTERS="$PWD/weights/CSVR"
hf download yisuanwang/CSVR --local-dir "$CSVR_ADAPTERS"
(cd "$CSVR_ADAPTERS" && sha256sum --check SHA256SUMS)
export CSVR_ADAPTER="$CSVR_ADAPTERS/lora_weights_step_02800.safetensors"
```

### Render a neural video

Follow the [renderer installation and LTX-2.5 download instructions](docs/models.md#model-files) to set `CSVR_BASE`. Keep `CSVR_ADAPTER` from the download step in the same shell. The guide contains 329 frames (13.71 seconds), from the raised deck through release, landing and the start of the crossing. The first chunk produces nine RGB frames and each subsequent full chunk produces sixteen. [Model installation and weight inventory](docs/models.md)

```sh
csvr-render --weights "$CSVR_BASE" --adapter "$CSVR_ADAPTER" \
  --guide examples/gorge/guide.mp4 --anchor examples/gorge/anchor.png \
  --prompt-file examples/gorge/prompt.txt --out outputs/gorge --steps 3
```

The renderer publishes individual chunk MP4s, a continuous `video.mp4`, a browser player and `run.json`. Use `--tae-weights "$CSVR_TAE" --precision fp8` on Hopper to select the cached decoder and FP8 video projections used for the bundled preview. Use `--codec-device cuda:1` to pipeline encoding and decoding on a second GPU. The default uses one GPU and the LTX video decoder. A fresh output directory identifies each run.

The guide may also be a directory of **arriving** JPEGs. The renderer waits for each frame, encodes the current guide once per chunk, and commits target/reference keys and values on the final denoising step. The three-step profile weights the current reference as four, four and one copy across the three denoising steps. Its cache keeps two pinned chunks and a five-chunk window including the current chunk. [Live capture and observer controls](docs/multiplayer.md)

## Reproduce the results

### Reproduce the four-player comparisons

```sh
python benchmarks/four_player.py
```

The script reconstructs Tables S160 and S161 from the included counts and measurements using only the Python standard library. [Watch the suit-color intervention](https://yisuanwang.github.io/CSVR/responses/#colors). Two cameras must show the correct suit colors for the same player and time in both the original and color-switched replay. At full chroma, the three-step priority schedule (4, 4, 1) scores 54.3% and (1, 1, 1) scores 9.5%. The comparison is exploratory. It tests how the renderer updates a visible cue while the simulation stays fixed.

Table S161 separates the harbor trial used to select a chroma level, five held-out scene and seed pairs, and a repeat with a fresh seed. In the files, 'pool', 'tide' and 'lift' denote the pool, harbor and high toss. 'soft' denotes 55% chroma and 'vivid' denotes 130%.

### Reproduce the Physics-IQ table

This script requires NumPy, included by the [quick setup](#quick-setup).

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

## Citation

If you use CSVR in your research, please cite the [paper](https://arxiv.org/abs/2612.25010). [Download BibTeX](https://yisuanwang.github.io/CSVR/CSVR.bib)

```bibtex
@misc{chen2026csvr,
  title = {{CSVR}: Code as a World Simulator, Video Models as Real-Time Renderers},
  author = {Chen, Junhao and Zhang, Saining and Xiao, Weiqing and
            Chen, Mingjin and Lyu, Yuanbo and Gui, Ke and
            Zhang, Henghaofan and Sun, Mingze and Weng, Jiawei and
            Luo, Renkai and Qian, Rui and Guo, Jiarui and
            Dang, Zichen and Zhang, Zongzheng and Li, Chaojian and
            Zhao, Hao},
  year = {2026},
  eprint = {2612.25010},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.25010}
}
```

## License

**The original CSVR code is available solely for non-commercial academic research. Commercial use requires prior written permission from the applicable rights holders.** The repository includes separate terms for third-party code and assets. [CSVR Academic Research License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
