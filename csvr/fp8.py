"""Quantize merged video projections once, then scale each input token on Hopper."""

import re

import torch
from torch import nn
import triton
from triton import language as tl


@triton.jit
def normalize_rows(
    input_ptr,
    encoded_ptr,
    scale_ptr,
    columns: tl.constexpr,
    row_stride: tl.constexpr,
    col_stride: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    columns_idx = tl.arange(0, block)
    values = tl.load(
        input_ptr + row * row_stride + columns_idx * col_stride, mask=columns_idx < columns, other=0
    ).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(values), axis=0), 1.0e-12) / 448.0
    normalized = tl.clamp(values / scale, -448.0, 448.0)
    tl.store(encoded_ptr + row * columns + columns_idx, normalized, mask=columns_idx < columns)
    tl.store(scale_ptr + row, scale)


def encode_rows(tensor):
    assert tensor.ndim == 2 and tensor.is_cuda and tensor.dtype == torch.bfloat16
    rows, columns = tensor.shape
    quantized = torch.empty((rows, columns), device=tensor.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((rows, 1), device=tensor.device, dtype=torch.float32)
    normalize_rows[(rows,)](
        tensor,
        quantized,
        scales,
        columns,
        *tensor.stride(),
        triton.next_power_of_2(columns),
        num_warps=4 if columns <= 8192 else 8,
    )
    return quantized, scales


class RowScaledLinear(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        weight, scale = encode_rows(linear.weight.detach())
        self.register_buffer("weight_e4m3", weight, persistent=False)
        self.register_buffer("weight_scale", scale.transpose(0, 1), persistent=False)
        self.register_buffer(
            "bias", None if linear.bias is None else linear.bias.detach(), persistent=False
        )

    def forward(self, x):
        codes, scales = encode_rows(x.reshape(-1, self.in_features))
        result = torch._scaled_mm(
            codes,
            self.weight_e4m3.transpose(0, 1),
            scales,
            self.weight_scale,
            bias=self.bias,
            out_dtype=x.dtype,
            use_fast_accum=True,
        )
        return result.view(*x.shape[:-1], self.out_features)


def install_fp8(model, profile):
    """Run after adapter fusion so both arms start from identical learned weights."""
    assert profile in ("bf16", "ff8", "video8")
    if profile == "bf16":
        return []
    registered = []
    # Video attention output and QKV, plus the two video MLP matrices in each block.
    scope = r"transformer_blocks\.\d+\.(ff\..+|attn[12]\..+)"
    for name, linear in list(model.named_modules()):
        if not isinstance(linear, nn.Linear) or re.fullmatch(scope, name) is None:
            continue
        if profile == "ff8" and ".ff." not in name:
            continue
        if (
            min(linear.in_features, linear.out_features) < 1024
            or linear.in_features % 128
            or linear.out_features % 128
        ):
            continue
        parent, leaf = name.rsplit(".", 1)
        setattr(model.get_submodule(parent), leaf, RowScaledLinear(linear))
        registered.append(dict(name=name, inputs=linear.in_features, outputs=linear.out_features))
    count = len(model.transformer_blocks)
    assert len(registered) == count * (2 if profile == "ff8" else 10), registered[:12]
    return registered
