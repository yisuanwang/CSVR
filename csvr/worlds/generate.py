"""Generate a typed rigid-body program from a photograph and a physical instruction."""

import argparse
import json
from pathlib import Path


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", required=True, type=Path, help="Local Qwen vision-language model directory")
    cli.add_argument("--image", required=True, type=Path)
    cli.add_argument("--instruction", required=True)
    cli.add_argument("--out", required=True, type=Path, help="New output directory")
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--max-tokens", type=int, default=2600)
    args = cli.parse_args()
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from .scene_spec import compile_spec

    if args.max_tokens < 1:
        cli.error("--max-tokens must be positive")
    prompt = Path(__file__).with_name("compiler-prompt.txt").read_text()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=args.device,
    ).eval()
    with Image.open(args.image) as raw:
        image = raw.convert("RGB")
    image.thumbnail((640, 640), Image.Resampling.LANCZOS)
    messages = [
        {"role": "system", "content": prompt},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": "Instruction: " + args.instruction},
            ],
        },
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt").to(model.device)
    args.out.mkdir(parents=True, exist_ok=False)
    with torch.inference_mode():
        result = model.generate(**inputs, max_new_tokens=args.max_tokens, do_sample=False)
    raw = processor.batch_decode(result[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)[
        0
    ].strip()
    (args.out / "response.txt").write_text(raw)
    if raw.startswith("```") and raw.endswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    spec = json.loads(raw)
    if spec.get("supported") is False:
        raise SystemExit("Compiler marked this request unsupported. See response.txt")
    compile_spec(spec)
    (args.out / "spec.json").write_text(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    main()
