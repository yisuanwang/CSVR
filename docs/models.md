# Install the neural renderer

Use a CUDA-capable Linux host. The release was exercised with Python 3.10.21, PyTorch 2.13.0+cu132 and an 80 GB NVIDIA H800. The LTX packages are pinned together because the renderer uses their model builders. The core simulation and score aggregation also run independently of these packages.

From the CSVR repository root, save its absolute path and install into the upstream uv environment.

```sh
CSVR_SRC="$PWD"
git clone https://github.com/Lightricks/LTX-2.git ../LTX-2
git -C ../LTX-2 checkout 400fd31054597515f47125691032c04b1c3ee24e
git -C ../LTX-2 apply --check "$CSVR_SRC/patches/ltx-training.patch"
git -C ../LTX-2 apply "$CSVR_SRC/patches/ltx-training.patch"
cp patches/uv.lock ../LTX-2/uv.lock
(cd ../LTX-2 && uv sync --frozen --all-packages --python 3.10)
. ../LTX-2/.venv/bin/activate
uv pip install --python "$VIRTUAL_ENV/bin/python" -e "$CSVR_SRC"
```

The patch changes distributed preprocessing barriers, trainer scheduling, validation and duplicate checkpoint handling. Inference uses the pinned upstream package APIs. Consult the upstream instructions when selecting CUDA or attention kernels for other hardware. [Upstream installation](https://github.com/Lightricks/LTX-2/tree/400fd31054597515f47125691032c04b1c3ee24e)

## Code-only checkout

Skip the large replay directories when you only need the implementation and examples. Start in a new directory.

```sh
git clone --depth 1 --filter=blob:none --sparse https://github.com/yisuanwang/CSVR.git
cd CSVR
git sparse-checkout set --no-cone '/*' '!/docs/*' '/docs/*.md' '/docs/model-files.json' '/docs/preview.gif' '/docs/CSVR.bib'
```

## Model files

[Hugging Face weights](https://huggingface.co/yisuanwang/CSVR) · [Project and demo](https://yisuanwang.github.io/CSVR/#film) · [GitHub](https://github.com/yisuanwang/CSVR) · [arXiv 2612.25010](https://arxiv.org/abs/2612.25010)

Use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) from the CSVR repository root. Install it with `python -m pip install "huggingface_hub>=1.0"` if `hf` is missing. If access is restricted, sign in with `hf auth login` using an account that has access to the repository.

### LTX-2.5 base files

The renderer needs six [upstream components](https://huggingface.co/Lightricks/LTX-2.5), including the audio VAE and spatial upscaler used by the pipeline constructor. The split release embeds the text encoder sidecars. The following command preserves the expected subdirectories. If you already have these files, set `CSVR_BASE` to their parent directory.

```sh
export CSVR_BASE="$PWD/weights/LTX-2.5"
hf download Lightricks/LTX-2.5 \
  diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors \
  text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors \
  loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors \
  vae/ltx-2.5-video-vae-bf16.safetensors \
  vae/ltx-2.5-audio-vae-bf16.safetensors \
  latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors \
  --local-dir "$CSVR_BASE"
```

### CSVR task adapters

| File | Purpose |
| --- | --- |
| [`lora_weights_step_02800.safetensors`](https://huggingface.co/yisuanwang/CSVR/blob/main/lora_weights_step_02800.safetensors) | Causal adapter at step 2,800. Use this for the drawbridge example. |
| [`student_upd_00010.safetensors`](https://huggingface.co/yisuanwang/CSVR/blob/main/student_upd_00010.safetensors) | Alternative causal student after teacher-velocity distillation. Select this in place of the step 2,800 adapter. |
| [`clay2real-gt676-r32.safetensors`](https://huggingface.co/yisuanwang/CSVR/blob/main/clay2real-gt676-r32.safetensors) | Bidirectional appearance teacher for training with a supervision strength of 1.2. |

For the drawbridge example, download one adapter (about 312 MiB).

```sh
export CSVR_ADAPTERS="$PWD/weights/CSVR"
hf download yisuanwang/CSVR lora_weights_step_02800.safetensors LICENSE \
  --local-dir "$CSVR_ADAPTERS"
export CSVR_ADAPTER="$CSVR_ADAPTERS/lora_weights_step_02800.safetensors"
```

To get all adapters (about 937 MiB), the license, and the checksum manifest, run the full download instead.

```sh
export CSVR_ADAPTERS="$PWD/weights/CSVR"
hf download yisuanwang/CSVR --local-dir "$CSVR_ADAPTERS"
(cd "$CSVR_ADAPTERS" && sha256sum --check SHA256SUMS)
export CSVR_ADAPTER="$CSVR_ADAPTERS/lora_weights_step_02800.safetensors"
```

Select a single causal adapter for inference. To try the distilled variant, set `CSVR_ADAPTER="$CSVR_ADAPTERS/student_upd_00010.safetensors"`. The [inventory](model-files.json) lists SHA-256 hashes for the distribution copies. The student stores the initialization filename in its metadata and preserves every training tensor byte. See the [training guide](training.md) for the teacher.

### Run the example

Use the same shell and working directory as the downloads.

```sh
csvr-render --weights "$CSVR_BASE" --adapter "$CSVR_ADAPTER" \
  --guide examples/gorge/guide.mp4 --anchor examples/gorge/anchor.png \
  --prompt-file examples/gorge/prompt.txt --out outputs/gorge --steps 3
```

### Optional cached decoding

For cached decoding, download `taeltx2_3_wide.pth` from the pinned TAEHV revision and keep the original filename because the upstream loader identifies the architecture from it. Set `CSVR_TAE` to that file. The reference package also supports the upstream diffusion video decoder with one preceding latent and zero look-ahead. [TAEHV release](https://github.com/madebyollin/taehv/tree/32ac0146b11007cda5a57b60a3b35653361fb8a4)

## Chunk timings

`run.json` includes cold time to each completed chunk and steady publication intervals. The throughput divides the number of newly published frames after warm-up by the elapsed time for those completions. For a warm interval, the run needs at least one completion after `--warmup-chunks`. These file-publication timestamps include codec work. Measuring action-to-observation latency also requires capture, input transport, display, and the observer's playback clock. The convenience runner uses host handoff buffers. The paper's hardware serving measurements have their own configurations and timing boundaries.
