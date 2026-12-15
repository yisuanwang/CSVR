"""Decode committed LTX blocks with one-frame feature history per recurrent layer."""

from .third_party.taehv import taehv as release

import torch


class CachedDecoder:
    """Run the released causal TAE decoder in one batch per arriving latent block."""

    def __init__(self, model, recurrent_layers):
        self.model = model
        self.recurrent_layers = recurrent_layers
        self.reset()

    def reset(self):
        self.history = {}
        self.started = False

    @torch.inference_mode()
    def step(self, latent):
        assert latent.ndim == 5 and latent.shape[0] == 1 and latent.shape[1] == self.model.latent_channels
        frames = latent[0].movedim(1, 0).contiguous(memory_format=torch.channels_last)
        for index, layer in enumerate(self.model.decoder):
            if isinstance(layer, self.recurrent_layers):
                last = self.history.get(index)
                if last is None:
                    last = torch.zeros_like(frames[:1])
                previous = torch.cat((last, frames[:-1]), dim=0)
                self.history[index] = frames[-1:].clone()
                frames = layer(frames, previous)
            else:
                frames = layer(frames)
        video = self.model.postprocess_output_frames(frames)
        if not self.started:
            video = video[self.model.frames_to_trim :]
            self.started = True
        return video

    @torch.inference_mode()
    def take(self, lat, first):
        if first:
            self.reset()
        output = self.step(lat)
        return output.permute(0, 2, 3, 1).contiguous()


def load_model(weights, device, dtype=torch.bfloat16):
    model = (
        release.TAEHV(str(weights)).to(device=device, dtype=dtype, memory_format=torch.channels_last).eval()
    )
    return CachedDecoder(model, (release.MemBlock, release.WideMemBlock))
