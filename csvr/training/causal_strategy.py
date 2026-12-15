"""Target-only flow matching with clean shadow, reference and noisy target tokens.

Reference and clean rows constrain which chunks can be observed. Loss is evaluated on
the noisy target rows. The optional first-frame anchor has zero timestep and zero loss.
The block-causal layout follows the role-based formulation used in SolarWM.
"""

from __future__ import annotations

import json
import os
from typing import Any

import torch
from ltx_core.model.transformer.modality import Modality
from ltx_trainer.training_strategies.flexible import (
    FlexibleStrategy,
    FlexibleStrategyConfig,
    ModalityConfig,
    ModalityProcessingResult,
    ReferenceConditionConfig,
)
from ltx_trainer.timestep_samplers import TimestepSampler

ROLE_REF, ROLE_CLEAN, ROLE_NOISY = 0, 1, 2


def block_causal_allow(
    chunk: torch.Tensor, role: torch.Tensor, window: int, mode: str = "strict"
) -> torch.Tensor:
    """Build a query-by-key visibility matrix for the requested token roles.
    Reference queries may see earlier clean chunks under refpast visibility.
    The full mode is used by the bidirectional teacher.
    """
    dq, dk = chunk[:, None], chunk[None, :]
    rq, rk = role[:, None], role[None, :]
    delta = dq - dk
    ref_k, clean_k, noisy_k = rk == ROLE_REF, rk == ROLE_CLEAN, rk == ROLE_NOISY
    in_window = (delta >= 0) & (delta < window)
    allow = torch.zeros_like(delta, dtype=torch.bool)
    if mode == "full":
        return torch.ones_like(delta, dtype=torch.bool)
    allow |= (rq == ROLE_REF) & ref_k & (delta >= 0)
    if mode == "refpast":
        allow |= (rq == ROLE_REF) & clean_k & (delta >= 1) & (delta < window)
    allow |= (rq == ROLE_CLEAN) & ((ref_k & (delta >= 0)) | (clean_k & in_window))
    allow |= (rq == ROLE_NOISY) & (
        (ref_k & (delta >= 0)) | (clean_k & (delta >= 1) & (delta < window)) | (noisy_k & (delta == 0))
    )
    return allow


class CausalStrategy(FlexibleStrategy):
    def __init__(self, config: FlexibleStrategyConfig):
        super().__init__(config)
        cfg_path = os.environ.get("CAUSAL_CFG")
        cfg = json.loads(open(cfg_path).read()) if cfg_path else {}
        self.chunk_latents = int(cfg.get("chunk_latents", 2))
        self.window_chunks = int(cfg.get("window_chunks", 5))
        self.first_frame_prob = float(cfg.get("first_frame_prob", 1.0))
        self.history_sigma_max = float(cfg.get("history_sigma_max", 0.0))  # >0: mildly noise the shadow
        self.loss_chunks = cfg.get("loss_chunks", "all")  # "all" | "last" (only the newest chunk)
        self.mask_mode = cfg.get("mask_mode", "strict")  # "strict" | "refpast" (see block_causal_allow)
        self.history_noise_hidden = bool(cfg.get("history_noise_hidden", True))
        self._mask_cache: dict[tuple, torch.Tensor] = {}
        ref = [
            c
            for c in (config.video.conditions if config.video else [])
            if isinstance(c, ReferenceConditionConfig)
        ]
        if len(ref) != 1:
            raise ValueError("CausalStrategy needs exactly one `reference` condition on video")
        self.ref_cfg = ref[0]
        print(
            f"[causal] C={self.chunk_latents} latents/chunk  W={self.window_chunks}  first_frame_p={self.first_frame_prob}"
            f"  history_sigma_max={self.history_sigma_max}  loss_chunks={self.loss_chunks}  mask_mode={self.mask_mode}",
            flush=True,
        )

    # -- the whole modality pipeline is replaced for video; audio (if any) falls back to the parent --
    def _process_modality(
        self,
        modality_config: ModalityConfig | None,
        batch: dict[str, Any],
        modality_key: str,
        timestep_sampler: TimestepSampler,
    ) -> ModalityProcessingResult | None:
        if modality_config is None:
            return None
        if modality_key != "video" or not modality_config.is_generated:
            return super()._process_modality(modality_config, batch, modality_key, timestep_sampler)

        data = self._patchify_latent_data(batch["video_latents"], "video")
        x = data.latents  # (B, S, D), tokens frame-major
        B, S, D = x.shape
        dev, dtype = x.device, x.dtype
        hw = data.height * data.width
        T = data.num_frames
        assert S == T * hw, (S, T, hw)
        C, W = self.chunk_latents, self.window_chunks
        frame = torch.arange(S, device=dev) // hw
        chunk_t = frame // C  # (S,)

        conditions = batch["conditions"]
        prompt_embeds = conditions["video_prompt_embeds"]
        prompt_mask = conditions["prompt_attention_mask"]

        # noisy copy: one sigma per sample, flow-matching target
        sigmas = timestep_sampler.sample_for(x)
        noise = torch.randn_like(x)
        s = sigmas.view(-1, 1, 1)
        noisy = (1 - s) * x + s * noise
        targets = noise - x
        t_noisy = sigmas.view(-1, 1).expand(B, S).clone()
        loss_mask = torch.ones(B, S, dtype=torch.bool, device=dev)
        if self.loss_chunks == "last":
            loss_mask &= (chunk_t == chunk_t.max())[None, :]

        # first-frame anchor (what the served model gets as the keyframe): frame 0 of the noisy copy is clean
        ff = (torch.rand(B, device=dev) < self.first_frame_prob).view(B, 1) & (frame == 0)[None, :]
        noisy = torch.where(ff[..., None], x, noisy)
        t_noisy = torch.where(ff, torch.zeros_like(t_noisy), t_noisy)
        loss_mask &= ~ff

        # clean shadow = the history the served model will have in its KV cache (optionally lightly noised)
        shadow = x
        t_shadow = torch.zeros(B, S, device=dev, dtype=dtype)
        if self.history_sigma_max > 0:
            # drift proxy: perturb the clean history the model conditions on. With history_noise_hidden the shadow
            # rows keep timestep 0 (the model must treat imperfect history as if it were clean, as at inference);
            # otherwise the noise level is exposed through the timesteps.
            hs = torch.rand(B, 1, 1, device=dev, dtype=dtype) * self.history_sigma_max
            shadow = (1 - hs) * x + hs * torch.randn_like(x)
            if not self.history_noise_hidden:
                t_shadow = hs.view(B, 1).expand(B, S).to(dtype)

        pos = self._get_video_positions(
            num_frames=T, height=data.height, width=data.width, batch_size=B, fps=data.fps, device=dev
        )

        # reference (coarse) tokens, positions as the parent builds them (scale factors are 1 for our data)
        ref = self._patchify_latent_data(batch[self.ref_cfg.latents_dir], "video")
        xr = ref.latents
        Sr = xr.shape[1]
        assert Sr == S, "causal Stage1 expects reference and target latents with identical shapes"
        pos_r = self._get_video_positions(
            num_frames=ref.num_frames,
            height=ref.height,
            width=ref.width,
            batch_size=B,
            fps=ref.fps,
            device=dev,
        )

        latent = torch.cat([xr, shadow, noisy], dim=1)
        positions = torch.cat([pos_r, pos, pos], dim=2)
        timesteps = torch.cat([torch.zeros(B, Sr, device=dev, dtype=dtype), t_shadow, t_noisy], dim=1)
        full_loss_mask = torch.cat(
            [
                torch.zeros(B, Sr, dtype=torch.bool, device=dev),
                torch.zeros(B, S, dtype=torch.bool, device=dev),
                loss_mask,
            ],
            dim=1,
        )

        key = (T, hw, C, W, str(dev))
        if key not in self._mask_cache:
            chunk_all = torch.cat([chunk_t, chunk_t, chunk_t])
            role_all = torch.cat(
                [
                    torch.full((Sr,), ROLE_REF, device=dev),
                    torch.full((S,), ROLE_CLEAN, device=dev),
                    torch.full((S,), ROLE_NOISY, device=dev),
                ]
            )
            self._mask_cache.clear()
            self._mask_cache[key] = block_causal_allow(chunk_all, role_all, W, self.mask_mode).to(dtype)
        attn = self._mask_cache[key][None].expand(B, -1, -1)

        modality = Modality(
            enabled=True,
            latent=latent,
            sigma=sigmas,
            timesteps=timesteps,
            positions=positions,
            context=prompt_embeds,
            context_mask=prompt_mask,
            attention_mask=attn,
        )
        return ModalityProcessingResult(modality=modality, targets=targets, loss_mask=full_loss_mask)

    def get_checkpoint_metadata(self) -> dict[str, Any]:
        md = super().get_checkpoint_metadata()
        md["causal_chunk_latents"] = str(self.chunk_latents)
        md["causal_window_chunks"] = str(self.window_chunks)
        return md
