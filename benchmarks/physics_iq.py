"""Reproduce the paper's Physics-IQ Original scores and paired uncertainty from scenario-level measurements."""

import argparse
import csv
from pathlib import Path
import numpy as np

COMPONENTS = (
    "spatial_iou_v1",
    "weighted_spatial_iou_v1",
    "spatiotemporal_iou_v1",
    "v1_mse",
    "variance_spatial",
    "variance_weighted_spatial",
    "variance_spatiotemporal_iou",
    "variance_mse",
)
NAMES = {
    "codestream": "CSVR",
    "pretrained-ltx": "Pretrained LTX-2.5",
    "eden": "EdenLive",
    "longlive": "LongLive 2",
    "frozen-frame": "Frozen frame",
}


def score(samples):
    means = samples.mean(axis=-2)
    variance = np.round(means[..., 4:7], 5)
    variance[..., 1:] = np.round(means[..., 5:7], 4)
    if np.any(variance <= 0):
        raise ValueError("Expected positive reference IoU variance")
    raw = (means[..., :3] / variance).mean(axis=-1) - (means[..., 3] - np.round(means[..., 7], 4))
    return np.round(100 * np.clip(raw, 0, 1), 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv", nargs="?", type=Path, default=Path(__file__).with_name("physics_iq_scenarios.csv")
    )
    args = parser.parse_args()
    data = {}
    with args.csv.open() as handle:
        for row in csv.DictReader(handle):
            group = data.setdefault(row["method"], {})
            if row["scenario"] in group:
                raise ValueError("Duplicate method/scenario pair")
            group[row["scenario"]] = [float(row[k]) for k in COMPONENTS]
    names = sorted(data["codestream"])
    if (
        set(data) != set(NAMES)
        or len(names) != 66
        or any(set(group) != set(names) for group in data.values())
    ):
        raise ValueError("Expected all five methods on the same 66 scenarios")
    draws = np.random.default_rng(73139).integers(len(names), size=(5000, len(names)))
    matrices = {method: np.array([group[name] for name in names]) for method, group in data.items()}
    scores = {method: score(matrix[draws]) for method, matrix in matrices.items()}
    print("Method                 Score    95% CI             CSVR minus method [95% CI]")
    for method, label in NAMES.items():
        value = score(matrices[method])
        low, high = np.quantile(scores[method], [0.025, 0.975])
        gap = ""
        if method != "codestream":
            lower, upper = np.quantile(scores["codestream"] - scores[method], [0.025, 0.975])
            gap = f"{score(matrices['codestream']) - value:+.2f} [{lower:+.2f}, {upper:+.2f}]"
        print(f"{label:22}{value:5.2f}    [{low:.2f}, {high:.2f}]     {gap}")


if __name__ == "__main__":
    main()
