"""Load task and sampling adapters with the scaling used by LTX adapter fusion."""

from pathlib import Path
import re
from peft import LoraConfig, set_peft_model_state_dict
from safetensors import safe_open
from safetensors.torch import load_file

TARGETS_R32 = [
    "attn1.to_k",
    "attn1.to_q",
    "attn1.to_v",
    "attn1.to_out.0",
    "attn2.to_k",
    "attn2.to_q",
    "attn2.to_v",
    "attn2.to_out.0",
    "ff.net.0.proj",
    "ff.net.2",
]


def comfy_to_peft(sd: dict) -> dict:
    return {k.replace("diffusion_model.", "", 1): v for k, v in sd.items()}


def lora_config_from_file(path: Path, strength: float) -> LoraConfig:
    """LoraConfig reproducing ltx-core's fuse (W += strength·B@A): per-module rank, alpha = rank·strength."""
    mods, ranks = [], {}
    with safe_open(str(path), "pt") as f:
        for k in f.keys():
            if k.endswith("lora_A.weight"):
                m = k.replace("diffusion_model.", "", 1)[: -len(".lora_A.weight")]
                r = f.get_slice(k).get_shape()[0]
                mods.append(m)
                ranks[m] = r
    base_r = max(set(ranks.values()), key=list(ranks.values()).count)
    rank_pattern = {re.escape(m) + "$": r for m, r in ranks.items() if r != base_r}
    # Rank overrides apply only where the checkpoint rank differs from the default.
    alpha_pattern = {re.escape(m) + "$": r * strength for m, r in ranks.items() if r != base_r}
    return LoraConfig(
        r=base_r,
        lora_alpha=base_r * strength,
        target_modules=mods,
        rank_pattern=rank_pattern,
        alpha_pattern=alpha_pattern,
        lora_dropout=0.0,
        init_lora_weights=False,
    )


def r32_config(strength: float) -> LoraConfig:
    return LoraConfig(
        r=32, lora_alpha=32 * strength, target_modules=TARGETS_R32, lora_dropout=0.0, init_lora_weights=True
    )


def load_adapter(model, name: str, path: Path):
    # like ltx-trainer._load_lora_checkpoint: load into the LoRA-injected base (param names have no base_model.model. prefix)
    res = set_peft_model_state_dict(
        model.get_base_model(), comfy_to_peft(load_file(str(path))), adapter_name=name
    )
    unexpected = getattr(res, "unexpected_keys", [])
    if unexpected:
        raise RuntimeError(f"{name}: {len(unexpected)} unexpected keys, e.g. {unexpected[:3]}")
