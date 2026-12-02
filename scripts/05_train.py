"""Train one model of gnns.MODELS on an instances file; write results/runs/<name>/ (train.train).

The instances file needs its components, descriptors and features (scripts 02 and 03). The split is "size" by default:
train and val up to n = features.SIZE_SPLIT_MAX_N, test above. The run goes through all --epochs (the cosine anneals
the learning rate to 0); best.pt holds the epoch with the lowest val loss.

Usage: python scripts/05_train.py [--suite PATH] [--model NAME] [--split random|family|size] [--held-out NAME]
                                  [--epochs N] [--seed N] [--max-nodes N] [--name NAME]
"""
import argparse
from pathlib import Path

import torch

from tnsched import config, features, gnns, train


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--suite", type=Path, default=config.INSTANCES_DIR / "classifier.jsonl", help="the instances file")
    ap.add_argument("--model", choices=list(gnns.MODELS), default="gin")
    ap.add_argument("--split", choices=list(features.SPLITS), default="size")
    ap.add_argument("--held-out", default=None, help="the family or member left out by split family")
    ap.add_argument("--epochs", type=int, default=train.TrainConfig.epochs)
    ap.add_argument("--seed", type=int, default=train.TrainConfig.seed)
    ap.add_argument("--max-nodes", type=int, default=train.TrainConfig.max_nodes, help="nodes per batch")
    ap.add_argument("--name", default=None, help="default: <model>_<split>[_<held-out>]_s<seed>")
    args = ap.parse_args()

    held_out = f"_{args.held_out}" if args.held_out else ""
    name = args.name or f"{args.model}_{args.split}{held_out}_s{args.seed}"
    cfg = train.TrainConfig(name=name, model=args.model, split=args.split, held_out=args.held_out, seed=args.seed,
                          epochs=args.epochs, max_nodes=args.max_nodes, suite=str(args.suite))
    print(config.json_line(cfg.to_json()))
    run_dir = train.train(cfg, verbose=True)
    if torch.cuda.is_available():
        print(f"GPU peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    print(f"-> {run_dir}")


if __name__ == "__main__":
    main()
