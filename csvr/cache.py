"""Chunk-causal video self-attention with reusable current-reference projections."""

from collections import deque
from functools import partial

import torch


class LayerHistory:
    def __init__(self, window, sink):
        self.recent = deque(maxlen=window - 1)
        self.sink = []
        self.sink_size = sink
        self.reference = None

    def attend(self, module, query, key, value, mode, copies):
        pairs = [*self.sink, *self.recent]
        if mode != "reference":
            if self.reference is None:
                raise RuntimeError("Encode this chunk's reference before denoising")
            pairs.extend([self.reference] * copies)
        pairs.append((key, value))
        keys, values = zip(*pairs)
        output = module.attention_function(query, torch.cat(keys, 1), torch.cat(values, 1), module.heads)
        if mode == "reference":
            self.reference = (key, value)
        elif mode == "commit":
            # Only one copy enters history. Pinned and rolling histories are independent.
            record = tuple(
                torch.cat((current, ref), 1) for current, ref in zip((key, value), self.reference)
            )
            if len(self.sink) < self.sink_size:
                self.sink.append(record)
            self.recent.append(record)
            self.reference = None
        return output


class ChunkAttention:
    def __init__(self, transformer, window=5, sink=2):
        if window < 1 or sink < 0:
            raise ValueError("window must be positive and sink nonnegative")
        self.mode = "reference"
        self.copies = 1
        for block in transformer.transformer_blocks:
            module = block.attn1
            module.forward = partial(self.forward, module, LayerHistory(window, sink))

    def forward(
        self,
        module,
        history,
        x,
        context=None,
        mask=None,
        pe=None,
        k_pe=None,
        perturbation_mask=None,
        all_perturbed=False,
    ):
        context = x if context is None else context
        query, key = module.preattention_function(
            module.to_q(x), module.to_k(context), module, mask, pe, k_pe
        )
        output = history.attend(module, query, key, module.to_v(context), self.mode, self.copies)
        if module.to_gate_logits is not None:
            output = module.gated_attention_function(x, output, module)
        return module.to_out(output)
