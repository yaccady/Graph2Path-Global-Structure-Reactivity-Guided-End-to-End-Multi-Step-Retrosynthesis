"""Verify the hyperparameters reported in the Chemical Papers manuscript."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


PAPER_SETTINGS = {
    "evaluation.beam_width": 50,
    "evaluation.mu": 0.5,
    "model.gnn_type": "chemical_gat",
    "model.gnn_hidden_size": 256,
    "model.gnn_depth": 3,
    "model.gnn_heads": 4,
    "model.hidden_size": 256,
    "model.max_ep_len": 10,
    "model.n_heads": 8,
    "model.n_layers": 6,
    "model.use_bde_as_feature": False,
    "model.use_electronegativity_as_feature": False,
    "optimizer.lr": 1e-4,
    "optimizer.weight_decay": 1e-4,
    "train.batch_size": 64,
    "train.lambda_atom": 1,
    "train.lambda_bond": 1,
    "train.patience": 10,
}


def nested_get(config: dict, dotted_key: str):
    value = config
    for key in dotted_key.split("."):
        value = value[key]
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "config",
        nargs="?",
        default="results/config.yaml",
        help="YAML configuration to check (default: results/config.yaml)",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    mismatches = []
    for key, expected in PAPER_SETTINGS.items():
        try:
            observed = nested_get(config, key)
        except KeyError:
            mismatches.append((key, "<missing>", expected))
            continue
        if observed != expected:
            mismatches.append((key, observed, expected))

    if mismatches:
        print(f"{config_path} does not match the manuscript profile:")
        for key, observed, expected in mismatches:
            print(f"  {key}: observed={observed!r}, expected={expected!r}")
        return 1

    print(f"{config_path} matches all reported Chemical Papers settings.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
