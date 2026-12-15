# Paired-video adaptation and velocity distillation

The training collection comprises about 20 hours of Unreal Engine scene trajectories described in the manuscript. Each camera trajectory pairs a full-detail target with a synchronized simplified rendering. Render variants can decimate geometry, downsample textures, or replace selected objects by boxes. Supply data you have permission to use. The original scene assets and training videos are distributed separately from this source package.

## Prepare your own pairs

Create `dataset/pairs.json` and place videos relative to the JSON file. Both tracks must use the same camera, timeline, frame rate and aspect ratio. The renderer uses 24 fps. Use fixed scene-level train and evaluation splits before extracting overlapping windows.

```json
[
  {
    "video": "clips/gorge_target.mp4",
    "reference_video": "clips/gorge_coarse.mp4",
    "caption": "Two workers lower a timber footbridge over a mountain river."
  }
]
```

In the pinned LTX environment, run from the CSVR root with `CSVR_BASE` set as described in the [model guide](models.md).

```sh
python ../LTX-2/packages/ltx-trainer/scripts/process_dataset.py dataset/pairs.json \
  --resolution-buckets 960x544x89 \
  --model-path "$CSVR_BASE/diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors" \
  --text-encoder-path "$CSVR_BASE/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors" \
  --video-vae-path "$CSVR_BASE/vae/ltx-2.5-video-vae-bf16.safetensors" \
  --audio-vae-path "$CSVR_BASE/vae/ltx-2.5-audio-vae-bf16.safetensors" \
  --output-dir outputs/precomputed
```

The trainer consumes aligned `latents/`, `reference_latents/` and `conditions/` directories produced by this command. Select a resolution bucket supported by your clips and GPU.

## Train the adapters

1. Train a rank-32 appearance adapter on paired data using the bidirectional flexible strategy. Choose the update budget for your own dataset.
2. Initialize a fresh causal run from the appearance adapter. The reference, clean-history and noisy-target roles implement target-only flow matching. The released causal config uses two latent frames per chunk, five chunks per window and `refpast` visibility.
3. Initialize the student from a causal checkpoint and regress its current-chunk velocity on the frozen bidirectional teacher. The student sees a causal window, while the teacher has full visibility in that window. The first-frame anchor is excluded from the regression loss. Only student adapter parameters receive optimizer updates.

```sh
csvr-adapt --phase appearance --weights "$CSVR_BASE" --data outputs/precomputed \
  --out outputs/appearance --steps 100
csvr-adapt --phase causal --weights "$CSVR_BASE" --data outputs/precomputed \
  --init outputs/appearance/checkpoints/lora_weights_step_00100.safetensors \
  --out outputs/causal --steps 100
csvr-distill --weights "$CSVR_BASE" --data outputs/precomputed \
  --teacher outputs/appearance/checkpoints/lora_weights_step_00100.safetensors \
  --init outputs/causal/checkpoints/lora_weights_step_00100.safetensors \
  --out outputs/student --updates 100
```

The 100-update recipes illustrate the interfaces. The archived causal configuration used AdamW at 0.0001 with a budget of 4,000 updates, batch size one per worker and gradient clipping at 1. The ODE continuation used a student learning rate of 0.000003. The release exposes the velocity objective and its initial adapters. An exact replay of the authors' training trajectory requires the original data order, optimizer history and checkpoints. Use a new output directory for every run. `--init` initializes weights. For distributed execution, launch the matching Python module through `accelerate launch -m csvr.training.adapt` or `accelerate launch -m csvr.training.distill` with the same arguments.

## Generate an executable scene

The optional compiler accepts a local compatible Qwen vision-language checkpoint, a reference image and an instruction. It validates the returned rigid-body program before saving it. The hand-authored tabletop example can be run with the simulator alone.

```sh
csvr-generate --model "$CSVR_COMPILER" --image outputs/push/frame-000.png \
  --instruction "Apply a short horizontal push to the puck and let it strike the row of dominoes." \
  --out outputs/generated
csvr-world outputs/generated/spec.json outputs/generated-rollout --settle
```

The compiler supports rigid primitives and bounded forces or joint commands. A rejected generation retains its raw response for inspection. The resulting scene JSON schema and prompt are included in the package. [Compiler instructions](../csvr/worlds/compiler-prompt.txt)
