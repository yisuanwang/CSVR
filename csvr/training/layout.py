"""Token layouts for full-attention teacher and causal student windows."""

import torch
from ltx_core.components.patchifiers import VideoLatentPatchifier, get_pixel_coords
from ltx_core.model.transformer.modality import Modality
from ltx_core.types import SpatioTemporalScaleFactors, VideoLatentShape
from .causal_strategy import ROLE_NOISY, ROLE_REF, block_causal_allow

_PAT = VideoLatentPatchifier(patch_size=1)
SCALE = SpatioTemporalScaleFactors(8, 32, 32)


def patchify(x: torch.Tensor) -> torch.Tensor:
    return _PAT.patchify(x)


def video_positions(
    T: int, h: int, w: int, B: int, fps: float, device, *, first_latent: int = 0
) -> torch.Tensor:
    """(B, 3, S, 2) float positions in (seconds, pixel y, pixel x) with the causal first-frame fix -- the trainer's grid."""
    if first_latent < 0:
        raise ValueError("first_latent must be non-negative")
    lc = _PAT.get_patch_grid_bounds(
        output_shape=VideoLatentShape(batch=B, channels=128, frames=T, height=h, width=w), device=device
    )
    # Offset in latent coordinates BEFORE causal_fix. Restarting a local frame-0
    # grid and translating its pixel bounds shrinks the first interval to one
    # frame and shifts subsequent intervals by seven frames after window eviction.
    # This equals slicing the serving path's absolute grid, without constructing
    # the entire stream prefix for each window.
    if first_latent:
        lc[:, 0] += first_latent
    pos = get_pixel_coords(latent_coords=lc, scale_factors=SCALE, causal_fix=True).float()
    pos[:, 0] = pos[:, 0] / fps
    return pos


def window_modality(
    hist_tokens,
    cur_tokens,
    ref_tokens,
    t_cur,
    *,
    first_latent,
    T_win,
    h,
    w,
    fps,
    context,
    context_mask,
    chunk_latents,
    window,
    mode,
    use_keyframes_mask=False,
):
    """Inference-layout window: targets = [history clean | current noisy], then ref tokens for the same latents."""
    B, _, D = cur_tokens.shape
    dev, dtype = cur_tokens.device, cur_tokens.dtype
    hw = h * w
    target = torch.cat([hist_tokens, cur_tokens], 1) if hist_tokens is not None else cur_tokens
    S = target.shape[1]
    # absolute stream positions: window latents first_latent .. first_latent+T_win-1
    pos = video_positions(T_win, h, w, B, fps, dev, first_latent=first_latent)
    n_hist = 0 if hist_tokens is None else hist_tokens.shape[1]
    # t_cur may be a scalar (one noise level for the whole current chunk) or a per-token tensor (B, S-n_hist).
    # The per-token form is what Mask Forcing's dual-noise masking needs: some tokens carry a cleaner level.
    if torch.is_tensor(t_cur) and t_cur.dim() >= 2:
        t_rows = t_cur.to(device=dev, dtype=dtype).expand(B, S - n_hist)
    else:
        t_rows = torch.full((B, S - n_hist), float(t_cur), device=dev, dtype=dtype)
    timesteps = torch.cat(
        [
            torch.zeros(B, n_hist, device=dev, dtype=dtype),
            t_rows,
            torch.zeros(B, ref_tokens.shape[1], device=dev, dtype=dtype),
        ],
        1,
    )
    if (
        first_latent == 0 and n_hist == 0
    ):  # chunk 0: the clean anchor frame (frame 0) is conditioning, timestep 0 (as in the served pipeline)
        timesteps[:, :hw] = 0
    frame = torch.arange(S, device=dev) // hw
    chunk = frame // chunk_latents
    role = torch.cat(
        [torch.full((S,), ROLE_NOISY, device=dev), torch.full((S,), ROLE_REF, device=dev)]
    )  # targets act as one role for k<=q
    allow_t = block_causal_allow(torch.cat([chunk, chunk]), role, window, mode)
    # block_causal_allow's NOISY->NOISY rule is "same chunk only"; inference targets must also see earlier (clean) chunks:
    q_t = role == ROLE_NOISY
    dq, dk = chunk.repeat(2)[:, None], chunk.repeat(2)[None, :]
    allow_t = allow_t | (q_t[:, None] & q_t[None, :] & (dk <= dq))
    sig_scalar = (
        float(t_rows.float().mean()) if (torch.is_tensor(t_cur) and t_cur.dim() >= 2) else float(t_cur)
    )
    kf = None
    if use_keyframes_mask and first_latent == 0:
        kf = torch.zeros(B, 2 * S, 1, device=dev, dtype=dtype)
        kf[:, :hw] = 1  # only the stream's target frame 0 is a keyframe
    mod = Modality(
        enabled=True,
        latent=torch.cat([target, ref_tokens], 1),
        sigma=torch.full((B,), sig_scalar, device=dev, dtype=dtype),
        timesteps=timesteps,
        positions=torch.cat([pos, pos], 2),
        context=context,
        context_mask=context_mask,
        attention_mask=allow_t.to(dtype)[None].expand(B, -1, -1),
        keyframes_mask=kf,
    )
    return mod, S
