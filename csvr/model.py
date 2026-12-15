"""LTX-2.5 adapter loading and one state-prioritized update per arriving guide chunk."""

from pathlib import Path

import torch
from ltx_core.components.patchifiers import VideoLatentPatchifier, get_pixel_coords
from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps
from ltx_core.model.transformer.modality import Modality
from ltx_core.types import SpatioTemporalScaleFactors, VideoLatentShape
from ltx_pipelines import iclora_utils
from ltx_pipelines.ic_lora import ICLoraPipeline
from ltx_pipelines.utils.args import ImageConditioningInput
from ltx_pipelines.utils.model_paths import ModelPaths

from .cache import ChunkAttention
from .media import FPS

WEIGHTS = {
    "transformer": "diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors",
    "text_encoder": "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
    "video_vae": "vae/ltx-2.5-video-vae-bf16.safetensors",
    "audio_vae": "vae/ltx-2.5-audio-vae-bf16.safetensors",
    "distilled": "loras/ltx-2.5-22b-distilled-lora-450-bf16.safetensors",
    "upsampler": "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
}
SCHEDULES = {
    2: ((1.0, 0.725, 0.0), (4, 1)),
    3: ((1.0, 0.909375, 0.421875, 0.0), (4, 4, 1)),
    4: ((1.0, 0.909375, 0.725, 0.421875, 0.0), (4, 4, 1, 1)),
}
PATCH = VideoLatentPatchifier(patch_size=1)


def require(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Required file is missing: {path}")
    return str(path.resolve())


def pipeline(root, device, adapter=None):
    weights = {key: require(root / value) for key, value in WEIGHTS.items()}
    paths = ModelPaths.from_split(
        **{
            name + "_path": weights[name]
            for name in ("transformer", "text_encoder", "video_vae", "audio_vae")
        }
    )
    loras = []
    if adapter:
        for path in (require(adapter), weights["distilled"]):
            loras.append(LoraPathStrengthAndSDOps(path, 1.0, LTXV_LORA_COMFY_RENAMING_MAP))
    return ICLoraPipeline(
        model_paths=paths, spatial_upsampler_path=weights["upsampler"], loras=loras, device=device
    )


class Renderer:
    @torch.inference_mode()
    def __init__(self, args):
        self.device = torch.device(args.device)
        self.codec_device = torch.device(args.codec_device or args.device)
        self.height, self.width = args.height, args.width
        self.h, self.w = self.height // 32, self.width // 32
        self.sigmas, self.priority = SCHEDULES[args.steps]
        if args.unit_priority:
            self.priority = (1,) * args.steps
        self.dtype = torch.bfloat16
        self.random = torch.Generator(device=self.device).manual_seed(args.seed)
        self.decode_random = torch.Generator(device=self.codec_device).manual_seed(args.seed)
        pipe = pipeline(args.weights, self.device, args.adapter)
        codec = pipe if self.device == self.codec_device else pipeline(args.weights, self.codec_device)
        prompt = args.prompt_file.read_text(encoding="utf-8").strip()
        if not prompt:
            raise ValueError("The prompt file is empty")
        (context,) = pipe.prompt_encoder(
            [prompt],
            enhance_first_prompt=False,
            enhance_static_cache=False,
            enhance_prompt_image=require(args.anchor),
            enhance_prompt_seed=args.seed,
        )
        self.context = context.video_encoding
        self.encoder = codec.image_conditioner._build_encoder()
        images = codec.image_conditioner.resolve_crf(
            [ImageConditioningInput(str(args.anchor), 0, 1.0, None)]
        )
        cond = codec._create_conditionings(
            images=images,
            video_conditioning=[],
            height=self.height,
            width=self.width,
            num_frames=9,
            video_encoder=self.encoder,
            conditioning_attention_strength=1.0,
        )[0]
        anchor = cond.latent if hasattr(cond, "latent") else cond.keyframes[0]
        self.anchor = (anchor.unsqueeze(2) if anchor.ndim == 4 else anchor).to(self.device)
        self.transformer = pipe.stage_1._build_transformer()
        self.transformer = getattr(self.transformer, "velocity_model", self.transformer)
        if args.precision == "fp8":
            from .fp8 import install_fp8

            with torch.cuda.device(self.device):
                install_fp8(self.transformer, "video8")
        self.attention = ChunkAttention(self.transformer, args.window, args.sink)
        self.uses_keyframes = (
            bool(getattr(self.transformer, "use_keyframes_abs_pos_embedding", False))
            or getattr(self.transformer.video_args_preprocessor, "keyframes_pos_embedding", None)
            is not None
        )
        self.tae = None
        if args.tae_weights:
            from .decoder import load_model

            self.tae = load_model(require(args.tae_weights), self.codec_device)
        else:
            self.vae = codec.video_decoder._decoder_builder.build(
                device=self.codec_device, dtype=self.dtype
            ).eval()
        self.previous = None
        shape = VideoLatentShape(batch=1, channels=128, frames=2, height=self.h, width=self.w)
        self.grid = PATCH.get_patch_grid_bounds(output_shape=shape, device=self.device)

    @torch.inference_mode()
    def encode(self, frames):
        tensors = (torch.from_numpy(frame).unsqueeze(0) for frame in frames)
        pixels = iclora_utils.video_preprocess(
            tensors, self.height, self.width, self.dtype, self.codec_device
        )
        return self.encoder(pixels)[:, :, -2:].contiguous().cpu()

    def modality(self, tokens, sigma, positions, first, target):
        batch, length = tokens.shape[:2]
        times = torch.full((batch, length), sigma, device=self.device, dtype=self.dtype)
        keyframes = None
        if first:
            if target:
                times[:, : self.h * self.w] = 0
            if self.uses_keyframes:
                keyframes = torch.zeros((batch, length, 1), device=self.device, dtype=self.dtype)
                if target:
                    keyframes[:, : self.h * self.w] = 1
        return Modality(
            enabled=True,
            latent=tokens,
            sigma=times.new_tensor([sigma]),
            timesteps=times,
            positions=positions,
            context=self.context,
            context_mask=None,
            attention_mask=None,
            keyframes_mask=keyframes,
        )

    @torch.inference_mode()
    def generate(self, block, ref):
        grid = self.grid.clone()
        grid[:, 0] += 2 * block
        positions = get_pixel_coords(
            latent_coords=grid, scale_factors=SpatioTemporalScaleFactors(8, 32, 32), causal_fix=True
        ).float()
        positions[:, 0] /= FPS
        ref = PATCH.patchify(ref.to(self.device))
        first = block == 0
        self.attention.mode = "reference"
        self.transformer(
            video=self.modality(ref, 0.0, positions, first, False), audio=None, perturbations=None
        )
        current = torch.randn(
            (1, 128, 2, self.h, self.w), device=self.device, dtype=self.dtype, generator=self.random
        )
        if first:
            current[:, :, :1] = self.anchor
        for step, (sigma, next_sigma) in enumerate(zip(self.sigmas, self.sigmas[1:])):
            self.attention.mode = "commit" if step == len(self.priority) - 1 else "target"
            self.attention.copies = self.priority[step]
            batch = self.modality(PATCH.patchify(current), sigma, positions, first, True)
            velocity, _ = self.transformer(video=batch, audio=None, perturbations=None)
            velocity = velocity.reshape(1, 2, self.h, self.w, 128).permute(0, 4, 1, 2, 3)
            if first:
                velocity[:, :, :1] = 0
            current = current + (next_sigma - sigma) * velocity
        return current.cpu()

    @torch.inference_mode()
    def decode(self, latent, first):
        latent = latent.to(self.codec_device)
        if self.tae is not None:
            pixels = self.tae.take(latent, first)
        else:
            full = latent if first else torch.cat((self.previous, latent), dim=2)
            pixels = torch.cat(list(self.vae.decode_video(full, None, self.decode_random)), dim=0)
            if not first:
                pixels = pixels[-16:]
            self.previous = latent[:, :, -1:].clone()
        if len(pixels) != (9 if first else 16):
            raise RuntimeError(f"Decoder emitted an unexpected number of frames: {len(pixels)}")
        return pixels.float().clamp_(0, 1).mul_(255).round_().to(torch.uint8).cpu().numpy()
