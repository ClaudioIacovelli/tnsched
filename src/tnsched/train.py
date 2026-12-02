"""Training of the predictor: descriptors as labels. Run directory: results/runs/<name>/.

Reading order:
1. TrainConfig: everything a run depends on, saved as config.json;
2. Scaler: a transform per target and mean / std from the TRAIN samples only;
3. loss: Huber on the scaled numbers, BCE-with-logits on the binary targets, missing labels (NaN) contribute nothing;
4. train(config) -> run_dir: AdamW, warm-up + cosine, clipping at 1, validation every epoch, the
   best checkpoint by validation loss, metrics.csv.
The data are four files (scripts 01, 02, 03: the instances, their components, the descriptors, the features) read by
features.load_files; features.build_samples makes the train and val samples; to_graphs turns them into graphs of
PyTorch Geometric, batches_by_size groups graphs of similar size up to a number of nodes, and make_loader glues each
batch into one disconnected graph.
The details: docs/train.md.
"""
from __future__ import annotations

import csv
import dataclasses
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.loader import DataLoader

from . import config, features, gnns


# === 1. config ==========================================================================

@dataclass(frozen=True)
class TrainConfig:
    """One run. `model` is a gnns.MODELS name, or `spec` any gnns.Spec (spec wins)."""
    name: str = "run"
    model: str = "base"
    spec: gnns.Spec | None = None
    targets: tuple[str, ...] | None = None         # None: every target (features.TARGETS)
    split: str = "random"                          # one of features.SPLITS
    held_out: str | None = None                    # the family or member left out by split "family"
    seed: int = 0
    epochs: int = 100                              # the cosine runs over all of them; best.pt keeps the best by val
    lr: float = 1e-3
    weight_decay: float = 1e-2
    max_nodes: int = 20_000                        # nodes (tensors + indices) per batch: whole graphs are added until
                                                   # the next one would not fit; a larger graph is a batch of its own
    warmup_epochs: float = 1.0
    suite: str = str(config.INSTANCES_DIR / "classifier.jsonl")       # the instances file; its descriptors and features
                                                                 # files are named after it (scripts 02 and 03)

    def model_spec(self) -> gnns.Spec:
        return self.spec if self.spec is not None else gnns.model_spec(self.model)

    def target_names(self) -> tuple[str, ...]:
        return self.targets if self.targets is not None else tuple(features.TARGETS)

    def to_json(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        out["spec"] = self.model_spec().to_json()                # always the resolved spec: the run is reproducible
        return out


# === 2. the scaler =====================================================================

class Scaler:
    """z = (T(y) - mean) / std per target (columns of y (..., K)), T = log1p for a "log" target (features.TARGETS),
    else the identity; mean and std from the TRAIN rows only. A binary target has mean 0 and std 1: it is left alone.
    inverse() undoes it for reporting in the original units."""

    def __init__(self, targets: tuple[str, ...], mean: torch.Tensor, std: torch.Tensor) -> None:
        self.targets = tuple(targets)
        self.mean, self.std = mean, std                                                  # (K,)
        self.log = torch.tensor([features.TARGETS[t] == "log" for t in targets])        # (K,) bool

    @classmethod
    def fit(cls, targets: tuple[str, ...], y_train: torch.Tensor) -> Scaler:
        """y_train (n, K), NaN where a label is missing: the statistics are those of the labels that exist.
        ValueError naming the target if a "log" target has a label < 0 (log1p would need a clamp that hides it)."""
        log = torch.tensor([features.TARGETS[t] == "log" for t in targets])                 # (K,) bool
        for k, name in enumerate(targets):
            if bool(log[k]) and bool((y_train[:, k] < 0).any()):                         # NaN < 0 is False
                raise ValueError(f"the log target {name!r} has a label < 0: log1p needs labels >= 0")
        z = torch.where(log, torch.log1p(y_train.clamp(min=0)), y_train)                 # (n, K), NaN stays NaN
        mean = torch.nanmean(z, dim=0)
        std = torch.nanmean((z - mean) ** 2, dim=0).sqrt()
        binary = torch.tensor([features.TARGETS[t] == "binary" for t in targets])
        mean = torch.where(binary | mean.isnan(), torch.zeros_like(mean), mean)        # a target with no label: 0 and 1
        std = torch.where(binary | std.isnan() | (std < 1e-6), torch.ones_like(std), std)
        return cls(targets, mean, std)

    def transform(self, y: torch.Tensor) -> torch.Tensor:
        """(..., K) raw labels -> scaled."""
        z = torch.where(self.log.to(y.device), torch.log1p(y.clamp(min=0)), y)
        return (z - self.mean.to(y.device)) / self.std.to(y.device)

    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        """(..., K) scaled -> original units."""
        u = z * self.std.to(z.device) + self.mean.to(z.device)
        return torch.where(self.log.to(z.device), torch.expm1(u), u)

    def to_json(self) -> dict[str, Any]:
        return {"targets": list(self.targets), "mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Scaler:
        return cls(tuple(data["targets"]), torch.tensor(data["mean"]), torch.tensor(data["std"]))


# === 3. loss ============================================================================

def loss(pred: torch.Tensor, y: torch.Tensor, scaler: Scaler) -> torch.Tensor:
    """mean over the targets of (mean over the samples with a label of Huber(pred, scaled label)) for
    linear and log targets, BCE-with-logits for binary ones. pred and y are (B, K) in the order of
    scaler.targets, NaN where a label is missing; a target with no label in the batch contributes nothing."""
    z = scaler.transform(y)                                                    # (B, K)
    terms = []
    for k, name in enumerate(scaler.targets):
        have = ~torch.isnan(y[:, k])
        if not bool(have.any()):
            continue
        if features.TARGETS[name] == "binary":
            terms.append(F.binary_cross_entropy_with_logits(pred[have, k], z[have, k]))
        else:
            terms.append(F.huber_loss(pred[have, k], z[have, k], delta=1.0))
    if not terms:
        return pred.sum() * 0.0
    return torch.stack(terms).mean()


# === 4. train ===========================================================================

def to_graphs(inputs: list[features.ComponentInput], y: np.ndarray, encodings: tuple[str, ...]) -> list[HeteroData]:
    """The inputs of samples (features.Samples.inputs) and their labels y (N, K) as graphs of PyTorch Geometric with two
    kinds of nodes: the columns the encodings ask for (features.columns), native first.

    data["tensor"].x (T, F_t + k), data["index"].x (I, F_i + k),
    data["tensor", "carries", "index"].edge_index (2, E): column e is a tensor row and an index row that carries it;
    data.y (1, K). PyG glues B graphs into one disconnected graph: the rows of each kind are concatenated, the two rows
    of edge_index are shifted by the tensor and index rows of the graphs before, so no edge joins two graphs;
    batch["tensor"].batch and batch["index"].batch say which graph each row is of, and y becomes (B, K)."""
    tensor_columns, index_columns = features.columns("tensor", encodings), features.columns("index", encodings)
    out = []
    for i, x in enumerate(inputs):
        d = HeteroData()
        d["tensor"].x = torch.from_numpy(x.x_tensor[:, tensor_columns])          # a copy of those columns
        d["index"].x = torch.from_numpy(x.x_index[:, index_columns])
        d["tensor", "carries", "index"].edge_index = torch.from_numpy(x.edge)
        d.y = torch.from_numpy(y[i:i + 1])                                        # (1, K)
        out.append(d)
    return out


def batches_by_size(data: list[HeteroData], max_nodes: int) -> list[list[int]]:
    """Batches of graphs of similar size: the graphs sorted by node count (stable), cut greedily so that a batch has at
    most max_nodes nodes (a larger graph alone). The attention units pad every graph of a batch to the largest, so they
    cost B n_max^2: a 10 000-node graph among 200 small ones would cost 200 x 10^8."""
    order = sorted(range(len(data)), key=lambda i: data[i].num_nodes)
    batches, nodes = [], 0
    for i in order:
        n = data[i].num_nodes
        if batches and nodes + n <= max_nodes:
            batches[-1].append(i)
            nodes += n
        else:
            batches.append([i])
            nodes = n
    return batches


def make_loader(data: list[HeteroData], batches: list[list[int]], order: Sequence[int]) -> DataLoader:
    """The batches of batches_by_size, in the given order: one epoch is len(order) steps."""
    return DataLoader(data, batch_sampler=[batches[j] for j in order])


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _lr_factor(step: int, warmup: int, total: int) -> float:
    """Linear warm-up to 1, then a cosine down to 0; it stays at 0 past `total`."""
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    progress = min((step - warmup) / max(total - warmup, 1), 1.0)
    return 0.5 * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def _val_loss(net: nn.Module, loader: DataLoader, scaler: Scaler, device: torch.device) -> float:
    net.eval()
    total, count = 0.0, 0
    for batch in loader:
        batch = batch.to(device)
        total += float(loss(net(batch), batch.y, scaler)) * batch.num_graphs
        count += batch.num_graphs
    return total / max(count, 1)


def train(cfg: TrainConfig, files: tuple | None = None, run_root: Path | None = None, verbose: bool = False) -> Path:
    """Train and return the run directory (results/runs/<name>/): config.json (with "samples": how many in train, val,
    test, seen (val or test samples whose component is in train) and too_large (components above
    features.RWPE_MAX_TENSORS, skipped), and "parameters"), metrics.csv (epoch, train loss, val loss, the best epoch so
    far, lr, seconds), best.pt (weights, scaler, config). The run goes through all cfg.epochs, so the cosine anneals
    the learning rate to 0; best.pt is the epoch with the lowest val loss. `files` is what features.load_files returns
    and may be given (tests, ablations); else it is read from cfg.suite. verbose prints the sample counts, the
    parameter count and one line per epoch."""
    # --- the data: files -> Samples -> Scaler -> batches ---
    _set_seeds(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = cfg.model_spec()
    targets = cfg.target_names()
    files = files if files is not None else features.load_files(Path(cfg.suite))
    samples = features.build_samples(files, cfg.split, cfg.held_out, targets)
    counts = {label: len(samples.indices(label)) for label in ("train", "val", "test", "seen")}
    counts["too_large"] = samples.too_large
    train_idx, val_idx = samples.indices("train"), samples.indices("val")
    scaler = Scaler.fit(targets, torch.from_numpy(samples.y[train_idx]))
    train_data = to_graphs([samples.inputs[i] for i in train_idx], samples.y[train_idx], spec.encodings)
    val_data = to_graphs([samples.inputs[i] for i in val_idx], samples.y[val_idx], spec.encodings)
    train_batches, val_batches = batches_by_size(train_data, cfg.max_nodes), batches_by_size(val_data, cfg.max_nodes)
    val_loader = make_loader(val_data, val_batches, range(len(val_batches)))

    # --- the loop: AdamW, warm-up + cosine over every epoch, the best checkpoint ---
    generator = torch.Generator().manual_seed(cfg.seed)                 # the order of the batches of each epoch
    net = gnns.build(spec, targets).to(device)
    parameters = gnns.count_parameters(net)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = len(train_batches)
    total, warmup = steps * cfg.epochs, int(steps * cfg.warmup_epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: _lr_factor(s, warmup, total))
    if verbose:
        print(f"samples {counts}, parameters {parameters}, {steps} batches per epoch")

    run_dir = (run_root or config.RESULTS_DIR / "runs") / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    run_config = {**cfg.to_json(), "samples": counts, "parameters": parameters,
                  "library_versions": config.library_versions()}
    (run_dir / "config.json").write_text(config.json_line(run_config) + "\n", encoding="utf-8")
    best, best_epoch = math.inf, 0
    t0 = time.perf_counter()
    with open(run_dir / "metrics.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["epoch", "train_loss", "val_loss", "best_epoch", "lr", "seconds"])
        for epoch in range(1, cfg.epochs + 1):
            net.train()
            seen, running = 0, 0.0
            order = torch.randperm(steps, generator=generator).tolist()
            for batch in make_loader(train_data, train_batches, order):
                batch = batch.to(device)
                value = loss(net(batch), batch.y, scaler)
                opt.zero_grad()
                value.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
                running += value.item() * batch.num_graphs
                seen += batch.num_graphs
            train_loss = running / max(seen, 1)
            val = _val_loss(net, val_loader, scaler, device) if val_idx else float("nan")
            score = val if val_idx else train_loss                  # no val samples: the train loss decides
            if score < best:
                best, best_epoch = score, epoch
                torch.save({"model": net.state_dict(), "scaler": scaler.to_json(), "config": cfg.to_json(),
                            "targets": list(targets), "epoch": epoch}, run_dir / "best.pt")
            seconds = time.perf_counter() - t0
            writer.writerow([epoch, train_loss, val, best_epoch, opt.param_groups[0]["lr"], seconds])
            fh.flush()
            if verbose:
                print(f"epoch {epoch:3d}  train {train_loss:.4f}  val {val:.4f}  best {best_epoch:3d}  {seconds:.0f} s")
    return run_dir

