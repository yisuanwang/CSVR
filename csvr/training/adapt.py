"""Train a paired-video appearance adapter or continue it with chunk-causal visibility."""

import argparse
from pathlib import Path
import os

import yaml

CONFIGS = Path(__file__).with_name("configs")


def configure(args):
    from ltx_trainer.config import LtxTrainerConfig
    from ..model import WEIGHTS, require

    config = yaml.safe_load((CONFIGS / "adapter.yaml").read_text())
    config["model"].update(
        {
            name + "_path": require(args.weights / WEIGHTS[name])
            for name in ("text_encoder", "video_vae", "audio_vae")
        }
    )
    config["model"]["model_path"] = require(args.weights / WEIGHTS["transformer"])
    config["model"]["load_checkpoint"] = require(args.init) if args.init else None
    config["data"]["preprocessed_data_root"] = str(args.data.resolve())
    config["output_dir"] = str(args.out.resolve())
    config["optimization"].update(
        steps=args.steps, learning_rate=args.lr, gradient_accumulation_steps=args.accum
    )
    config["checkpoints"]["interval"] = args.save_every
    return LtxTrainerConfig(**config)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--phase", choices=("appearance", "causal"), required=True)
    for name in ("weights", "data", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--init", type=Path, help="Starting task adapter")
    cli.add_argument("--steps", type=int, default=4000)
    cli.add_argument("--lr", type=float, default=1e-4)
    cli.add_argument("--accum", type=int, default=1)
    cli.add_argument("--save-every", type=int, default=100)
    cli.add_argument("--visibility-config", type=Path, default=CONFIGS / "visibility.json")
    cli.add_argument(
        "--check", action="store_true", help="Validate data layout and resolved configuration on CPU"
    )
    args = cli.parse_args()
    if args.phase == "causal" and args.init is None:
        cli.error("The causal phase requires --init pointing to a trained appearance adapter")
    if min(args.steps, args.save_every, args.accum) <= 0 or args.lr <= 0:
        cli.error("Training settings must be positive")
    config = configure(args)
    if args.check:
        print(f"Valid {args.phase} configuration with data at {args.data}")
        return
    import ltx_trainer.trainer as trainer_module
    from ltx_trainer.training_strategies.flexible import FlexibleStrategyConfig
    from .causal_strategy import CausalStrategy

    if args.phase == "causal":
        os.environ["CAUSAL_CFG"] = str(args.visibility_config.resolve(strict=True))
        original = trainer_module.get_training_strategy

        def strategy(user_config):
            return (
                CausalStrategy(user_config)
                if isinstance(user_config, FlexibleStrategyConfig)
                else original(user_config)
            )

        trainer_module.get_training_strategy = strategy
    from accelerate import PartialState

    state = PartialState()
    if state.is_main_process:
        args.out.mkdir(parents=True, exist_ok=False)
    state.wait_for_everyone()
    trainer = trainer_module.LtxvTrainer(config)
    trainer.train(disable_progress_bars=True)


if __name__ == "__main__":
    main()
