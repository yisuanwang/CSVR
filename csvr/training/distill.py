"""Distill a frozen bidirectional velocity target into a causal task adapter."""

import argparse
from pathlib import Path

import torch
from accelerate import Accelerator
from ltx_core.text_encoders.gemma import convert_to_additive_mask
from ltx_trainer.datasets import PrecomputedDataset
from ltx_trainer.model_loader import embedding_weight_paths, load_embeddings_processor, load_transformer
from ltx_trainer.timestep_samplers import ShiftedLogitNormalTimestepSampler
from peft import get_peft_model, get_peft_model_state_dict
from peft.tuners.tuners_utils import BaseTunerLayer
from safetensors.torch import save_file
from torch.utils.data import DataLoader

from ..model import WEIGHTS, require
from .adapters import load_adapter, lora_config_from_file, r32_config
from .layout import patchify, window_modality


def configure(model, active):
    for module in model.modules():
        if isinstance(module, BaseTunerLayer):
            module.set_adapter([active, "distilled"])
    for name, param in model.named_parameters():
        param.requires_grad_(".student." in name)


def window_loss(model, core, embeddings, sampler, batch, generator, device, mode):
    target = batch["video_latents"]["latents"].to(device, torch.bfloat16)
    guide = batch["reference_latents"]["latents"].to(device, torch.bfloat16)
    if target.shape != guide.shape or target.shape[0] != 1 or target.shape[2] < 2:
        raise ValueError(
            "Expected matching video and guide latents with B=1 and at least two latent frames"
        )
    _, _, frames, h, w = target.shape
    block = int(torch.randint(frames // 2, (1,), generator=generator))
    start = max(0, block - 4) * 2
    stop = 2 * block + 2
    past = patchify(target[:, :, start : stop - 2]) if stop - 2 > start else None
    clean = patchify(target[:, :, stop - 2 : stop])
    ref = patchify(guide[:, :, start:stop])
    sigma = sampler.sample_for(clean).clamp(0.02, 0.98).to(device=device, dtype=clean.dtype)
    noisy = (1 - sigma.view(-1, 1, 1)) * clean + sigma.view(-1, 1, 1) * torch.randn_like(clean)
    keep = torch.ones_like(clean[:, :, :1], dtype=torch.bool)
    if block == 0:
        keep[:, : h * w] = False
        noisy = torch.where(keep, noisy, clean)
    text = batch["conditions"]
    video = text.get("video_prompt_embeds", text.get("prompt_embeds")).to(device)
    audio = text.get("audio_prompt_embeds", video).to(device)
    mask = convert_to_additive_mask(text["prompt_attention_mask"].to(device), video.dtype)
    with torch.no_grad():
        ctx, _, cm = embeddings.create_embeddings(video, audio, mask)

    def modality(visibility):
        inputs, _ = window_modality(
            past,
            noisy,
            ref,
            sigma.item(),
            first_latent=start,
            T_win=stop - start,
            h=h,
            w=w,
            fps=float(batch["video_latents"]["fps"][0]),
            context=ctx,
            context_mask=cm,
            chunk_latents=2,
            window=5,
            mode=visibility,
        )
        return inputs

    offset = 0 if past is None else past.shape[1]
    rows = slice(offset, offset + clean.shape[1])
    configure(core, "teacher")
    with torch.no_grad():
        teacher, _ = core(video=modality("full"), audio=None, perturbations=None)
    configure(core, "student")
    student, _ = model(video=modality(mode), audio=None, perturbations=None)
    error = torch.where(keep, student[:, rows].float() - teacher[:, rows].float(), 0.0)
    return error.square().sum() / (keep.sum().clamp_min(1) * clean.shape[-1])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "data", "init", "teacher", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--updates", type=int, required=True)
    cli.add_argument("--save-every", type=int, default=100)
    cli.add_argument("--accum", type=int, default=1)
    cli.add_argument("--lr", type=float, default=3e-6)
    cli.add_argument("--seed", type=int, default=2026)
    cli.add_argument("--visibility", choices=("strict", "refpast"), default="strict")
    args = cli.parse_args()
    if min(args.accum, args.updates, args.save_every) < 1 or args.lr <= 0:
        cli.error("updates, accumulation, save interval and learning rate must be positive")
    acc = Accelerator(gradient_accumulation_steps=args.accum, mixed_precision="no")
    if acc.is_main_process:
        args.out.mkdir(parents=True, exist_ok=False)
    acc.wait_for_everyone()
    device = acc.device
    torch.manual_seed(args.seed + acc.process_index)
    transformer = require(args.weights / WEIGHTS["transformer"])
    text_encoder = require(args.weights / WEIGHTS["text_encoder"])
    distilled = Path(require(args.weights / WEIGHTS["distilled"]))
    base = load_transformer(checkpoint_path=transformer, device="cpu", dtype=torch.bfloat16)
    base.requires_grad_(False)
    base.set_gradient_checkpointing(True)
    model = get_peft_model(base, r32_config(1.0), adapter_name="student")
    model.add_adapter("distilled", lora_config_from_file(distilled, 1.0))
    model.add_adapter("teacher", r32_config(1.2))
    for name, path in (("student", args.init), ("distilled", distilled), ("teacher", args.teacher)):
        load_adapter(model, name, path)
    configure(model, "student")
    model.to(device)
    embeddings = load_embeddings_processor(
        checkpoint_path=embedding_weight_paths(transformer, text_encoder),
        gemma_model_path=text_encoder,
        device=device,
        dtype=torch.bfloat16,
    )
    embeddings.feature_extractor = None
    embeddings.requires_grad_(False)
    ds = PrecomputedDataset(
        str(args.data),
        {"latents": "video_latents", "reference_latents": "reference_latents", "conditions": "conditions"},
    )
    loader = DataLoader(ds, batch_size=1, shuffle=True, generator=torch.Generator().manual_seed(args.seed))
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    model, optim, loader = acc.prepare(model, optim, loader)
    core = acc.unwrap_model(model)
    sampler = ShiftedLogitNormalTimestepSampler()
    generator = torch.Generator().manual_seed(args.seed * 1000 + acc.process_index)
    done = 0
    while done < args.updates:
        for batch in loader:
            with acc.accumulate(model):
                loss = window_loss(
                    model, core, embeddings, sampler, batch, generator, device, args.visibility
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite velocity loss")
                acc.backward(loss)
                if acc.sync_gradients:
                    acc.clip_grad_norm_(params, 1.0)
                optim.step()
                optim.zero_grad()
            if not acc.sync_gradients:
                continue
            done += 1
            acc.print(f"Update {done}, velocity MSE {loss.item():.5f}")
            if acc.is_main_process and (done % args.save_every == 0 or done == args.updates):
                sd = get_peft_model_state_dict(core.get_base_model(), adapter_name="student")
                weights = {
                    "diffusion_model." + k.removeprefix("base_model.model."): v.detach().bfloat16().cpu()
                    for k, v in sd.items()
                }
                dest = args.out / f"student_upd_{done:05d}.safetensors"
                temp = dest.with_suffix(".tmp")
                save_file(weights, str(temp), metadata={"objective": "masked teacher velocity regression"})
                temp.replace(dest)
            if done == args.updates:
                break


if __name__ == "__main__":
    main()
