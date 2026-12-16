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

Set `CSVR_BASE` to a directory containing the following relative paths. The public split release embeds text-encoder sidecars. The audio and upsampler paths are part of the upstream pipeline constructor even for the video-only example. The SHA-256 inventory includes the authors' tested model files. [LTX-2.5 weights](https://huggingface.co/Lightricks/LTX-2.5) · [Inventory](model-files.json)

```text
diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors
text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors
vae/ltx-2.5-video-vae-bf16.safetensors
vae/ltx-2.5-audio-vae-bf16.safetensors
loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors
latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors
```

| Task adapter | Role |
| --- | --- |
| `clay2real-gt676-r32.safetensors` | Bidirectional appearance teacher. The velocity supervision uses strength 1.2. |
| `lora_weights_step_02800.safetensors` | Causal adaptation checkpoint used in the gorge replay. Pass at strength 1 with the sampling adapter. |
| `student_upd_00010.safetensors` | Causal student after the teacher-velocity continuation. It can be selected with the same rendering entry point. |

The intended model repository is `yisuanwang/CSVR` on Hugging Face. The code repository contains no model weights. The student checksum in the inventory describes the distribution copy, which stores just the initialization filename. All tensor bytes match the training checkpoint.

The source distribution contains the code and a decoded reference output. The project task adapters require separately authorized access. Set `CSVR_ADAPTER` to a local adapter file you have obtained or trained. Use `csvr-adapt` and `csvr-distill` for independently prepared data. [Training](training.md)

For cached decoding, download `taeltx2_3_wide.pth` from the pinned TAEHV revision and keep the original filename because the upstream loader identifies the architecture from it. Set `CSVR_TAE` to that file. The reference package also supports the upstream diffusion video decoder with one preceding latent and zero look-ahead. [TAEHV release](https://github.com/madebyollin/taehv/tree/32ac0146b11007cda5a57b60a3b35653361fb8a4)

## Chunk timings

`run.json` includes cold time to each completed chunk and steady publication intervals. The throughput divides the number of newly published frames after warm-up by the elapsed time for those completions. For a warm interval, the run needs at least one completion after `--warmup-chunks`. These file-publication timestamps include codec work. Measuring action-to-observation latency also requires capture, input transport, display, and the observer's playback clock. The convenience runner uses host handoff buffers. The paper's hardware serving measurements have their own configurations and timing boundaries.
