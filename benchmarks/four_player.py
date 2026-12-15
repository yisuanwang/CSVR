"""Recompute supplementary Tables S160 and S161 from per-trial measurements."""
import csv
import json
from itertools import product
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
SCENES = {"pool": 56, "tide": 78, "lift": 94}
SCHEDULES = ("111", "144", "414", "441")
SEEDS = (42, 2027, 4101)
THRESHOLDS = (0.25, 0.35, 0.45)


def colors(threshold=0.35):
    """Macro-average across seeds and scenes. Each score requires both cameras."""
    if threshold not in THRESHOLDS:
        raise ValueError("Choose a measured threshold of 0.25, 0.35 or 0.45")
    counts = {}
    with (ROOT / "four_player_color.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if float(row["threshold"]) != threshold:
                continue
            scene = row["scene"]
            key = row["guide"], row["schedule"], scene, int(row["seed"])
            n, stay, swap, both = (int(row[k]) for k in ("n", "stay", "swap", "both"))
            if (key in counts or n != SCENES[scene] or not 0 <= both <= min(stay, swap)
                    or stay + swap - both > n):
                raise ValueError(f"Duplicate or inconsistent trial {key}")
            counts[key] = tuple(100 * hits / n for hits in (stay, swap, both))
    if len(counts) != 2 * len(SCHEDULES) * len(SCENES) * len(SEEDS):
        raise ValueError("Incomplete color intervention")
    for guide, schedule in product(("native", "soft"), SCHEDULES):
        rows = {s: [counts[guide, schedule, s, seed] for seed in SEEDS] for s in SCENES}
        all_trials = [v for group in rows.values() for v in group]
        single = [mean(trial[i] for trial in all_trials) for i in (0, 1)]
        paired = [mean(v[2] for v in group) for group in rows.values()]
        yield f"{guide}-{schedule}", [*single, *paired, mean(v[2] for v in all_trials)]


def transfer():
    """Keep the chroma selection trial separate from transfer and repeat trials."""
    data = json.loads((ROOT / "four_player_transfer.json").read_text(encoding="utf-8"))
    select = [("tide", 42)]
    held_out = [pair for pair in product(SCENES, SEEDS[:2]) if pair not in select]
    groups = [
        ("select", select, ("clay", "gray", "soft", "rgb", "vivid")),
        ("transfer", held_out, ("clay", "gray", "soft", "rgb")),
        ("repeat", [("tide", 4101)], ("soft", "rgb")),
    ]
    metrics = ("timing", "spatial", "gap", "magnitude", "joint", "ball")
    for name, pairs, guides in groups:
        for guide in guides:
            trials = [data.pop(f"{s}-{guide}-{n}") for s, n in pairs]
            if any(len(t["files"]) != 4 for t in trials):
                raise ValueError("A four-camera trial is incomplete")
            yield f"{name}-{guide}", [mean(t[k] for t in trials) for k in metrics]
    if data:
        raise ValueError("Unexpected transfer trials")


if __name__ == "__main__":
    print("S160  Chroma   Original  Switched      Pool    Harbor      Toss      Mean (%)")
    for key, values in colors():
        print(f"{key:<13}" + "".join(f"{v:10.1f}" for v in values))
    print("\nS161  Trial          Time     Local   Gap (f)  Mag. (%)  Hue (%) Ball (cm)")
    for key, values in transfer():
        print(f"{key:<15}" + "".join(f"{v:10.4f}" for v in values[:2])
              + "".join(f"{v:10.2f}" for v in values[2:]))
