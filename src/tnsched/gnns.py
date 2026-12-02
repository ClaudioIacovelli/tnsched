"""The network: one GNN from the batch to the targets, built from the units of layers.py.

One connected component of a tensor network goes in as a bipartite graph (features.py): tensor rows and index rows.
A batch of B components is one disconnected graph (train.make_loader); the GNN returns one row of K numbers per graph:

    batch["tensor"].x (T, F_t + k), batch["index"].x (I, F_i + k)
      -> embed_tensor, embed_index         h_t (T, H), h_i (I, H), g = 0 (B, H)
      -> the Layers, one per LayerSpec     h_t (T, H), h_i (I, H), g (B, H)
      -> pool                              (B, P), P = 2 len(readout) H + 2
      -> one head mlp(P, 1, H) per target  (B, K), a logit for a binary target, a scaled number otherwise

Everything that distinguishes one published architecture from another is a unit of layers.py, chosen per depth in a
LayerSpec; a GnnSpec is the list of them, the width H and the input and output choices. The reference models (GIN,
GPS) are fixed classes with their own spec; build(spec) picks the class by the type of the spec.

Reading order:
1. GnnSpec;
2. GNN, count_parameters;
3. the reference models: GinSpec, GIN; GpsSpec, EmbedGps, GPS; Spec, build, spec_from_json;
4. MODELS, model_spec.
The details: docs/gnns.md.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torch_geometric.data import Batch
from torch_geometric.nn import GINConv, GPSConv

from . import features
from .layers import READOUTS, Layer, LayerSpec, to_homogeneous, check_name, graph_sum, mlp, mlp_bn, pool

# Without gradients (validation) nn.MultiheadAttention takes a fused fast path that needs about 10x the
# memory on a padded large graph (2.6 GB against 0.2 GB on one 6137-node graph, the attention of GPSConv): past the
# GPU, the Windows driver spills to shared memory and a minute-long validation follows. Off, the forward is the one of
# training (the same outputs to float32 rounding).
torch.backends.mha.set_fastpath_enabled(False)

# === 1. the spec ========================================================================

@dataclass(frozen=True)
class GnnSpec:
    """Which units make the GNN; every field has a default and one comment line."""
    hidden: int = 64                                     # H, the number of features of every node state
    layers: tuple[LayerSpec, ...] = (LayerSpec(),) * 6   # one per depth, L = len(layers); each carries its mixer
    share_weights: bool = False                          # one Layer applied L times: every entry must be equal
    encodings: tuple[str, ...] = ("rwpe",)               # names of features.ENCODINGS; () reads the native columns
    readout: tuple[str, ...] = ("mean", "max")           # the pools over the rows of each graph (layers.READOUTS)

    def __post_init__(self) -> None:
        check_name("encoding", self.encodings, features.ENCODINGS)
        check_name("readout", self.readout, READOUTS)
        if self.hidden < 1 or not self.layers or not self.readout:
            raise ValueError(f"hidden >= 1, at least one layer and one readout: {self.hidden}, {len(self.layers)}, "
                             f"{len(self.readout)}")
        if self.share_weights and len(set(self.layers)) > 1:
            raise ValueError("share_weights applies one Layer at every depth: every entry of layers must be equal")

    def to_json(self) -> dict[str, Any]:
        return {"architecture": "gnn", **dataclasses.asdict(self)}     # layers: one dict per LayerSpec


# === 2. the network =====================================================================

class GNN(nn.Module):
    """(B, K) = heads(pool(Layers(embed(tensor rows), embed(index rows)))); column k is targets[k].
    Operator form: none (non-linear); the Layers share their weights if spec.share_weights.
    Reference: [GSR17] (message passing); [CPPM22] (AllSet); [Car97] (one head per task)."""

    def __init__(self, spec: GnnSpec, targets: tuple[str, ...]) -> None:
        super().__init__()
        check_name("target", targets, features.TARGETS)
        self.spec = spec
        self.targets = targets
        H = spec.hidden
        self.embed_tensor = nn.Linear(len(features.columns("tensor", spec.encodings)), H)
        self.embed_index = nn.Linear(len(features.columns("index", spec.encodings)), H)
        built = spec.layers[:1] if spec.share_weights else spec.layers
        self.layers = nn.ModuleList([Layer(H, layer) for layer in built])
        n_pooled = 2 * len(spec.readout) * H + 2                                      # P
        self.heads = nn.ModuleList([mlp(n_pooled, 1, H) for _ in targets])

    def forward(self, batch: Batch) -> torch.Tensor:
        graph_t, graph_i, B = batch["tensor"].batch, batch["index"].batch, batch.num_graphs   # (T,), (I,): row -> graph
        edge = batch["tensor", "carries", "index"].edge_index                         # (2, E): tensor row, index row
        h_t = self.embed_tensor(batch["tensor"].x)                                    # (T, H)
        h_i = self.embed_index(batch["index"].x)                                      # (I, H)
        g = torch.zeros(B, self.spec.hidden, dtype=h_t.dtype, device=h_t.device)      # (B, H): virtual node, at zero
        for k in range(len(self.spec.layers)):
            layer = self.layers[0 if self.spec.share_weights else k]
            h_t, h_i, g = layer(h_t, h_i, g, edge, graph_t, graph_i, B)              # (T, H), (I, H), (B, H)
        pooled = pool(h_t, h_i, graph_t, graph_i, B, self.spec.readout)               # (B, P)
        return torch.cat([head(pooled) for head in self.heads], dim=1)                # (B, K)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# === 3. the reference models ============================================================

# Two published architectures, faithful to their papers and code, as the yardstick of the modular GNN.
# They read the incidence graph as a homogeneous graph (layers.to_homogeneous): one tensor hop is two layers there.
# Their layers are PyG's (GINConv, GPSConv), not the authors' repositories, which need their own data format or config.

@dataclass(frozen=True)
class GinSpec:
    """The GIN of [XHLJ19]; every field has a default and one comment line."""
    hidden: int = 64                         # H
    layers: int = 12                         # two per tensor hop: the receptive field of GnnSpec's 6 Layers
    encodings: tuple[str, ...] = ()          # the paper has none
    dropout: float = 0.5                     # on each depth's prediction, as in their code

    def __post_init__(self) -> None:
        check_name("encoding", self.encodings, features.ENCODINGS)
        if self.hidden < 1 or self.layers < 1 or not 0 <= self.dropout < 1:
            raise ValueError(f"hidden >= 1, layers >= 1, 0 <= dropout < 1: {self.hidden}, {self.layers}, "
                             f"{self.dropout}")

    def to_json(self) -> dict[str, Any]:
        return {"architecture": "gin", **dataclasses.asdict(self)}


class GIN(nn.Module):
    """(B, K) = sum over the depths j = 0..L of dropout(W_j sum-pool(h^(j))); h^(0) = embed,
    h^(j) = mlp_bn((1 + eps_j) h^(j-1) + A h^(j-1)) (PyG's GINConv) on the homogeneous graph; column k is targets[k].
    Operator form: none (non-linear).
    Reference: [XHLJ19] (GIN), eq. 4.1 and the readout of Sec. 4.2 (sum pooling of every depth, concatenated:
    one Linear per depth, summed, is the same map)."""

    def __init__(self, spec: GinSpec, targets: tuple[str, ...]) -> None:
        super().__init__()
        check_name("target", targets, features.TARGETS)
        self.spec = spec
        self.targets = targets
        H, K = spec.hidden, len(targets)
        # the two kinds keep their own columns and their own Linear: the node-type encoding of the homogeneous graph
        self.embed_tensor = nn.Linear(len(features.columns("tensor", spec.encodings)), H)
        self.embed_index = nn.Linear(len(features.columns("index", spec.encodings)), H)
        self.layers = nn.ModuleList([GINConv(mlp_bn(H), train_eps=True) for _ in range(spec.layers)])
        self.predict = nn.ModuleList([nn.Linear(H, K) for _ in range(spec.layers + 1)])   # W_j, one per depth
        self.dropout = nn.Dropout(spec.dropout)

    def forward(self, batch: Batch) -> torch.Tensor:
        graph_t, graph_i, B = batch["tensor"].batch, batch["index"].batch, batch.num_graphs
        edge = batch["tensor", "carries", "index"].edge_index                         # (2, E)
        h, edge, graph = to_homogeneous(self.embed_tensor(batch["tensor"].x), self.embed_index(batch["index"].x),
                                        edge, graph_t, graph_i)                       # (N, H), (2, 2E), (N,)
        out = self.dropout(self.predict[0](graph_sum(h, graph, B)))                   # (B, K): depth 0, the input
        for layer, predict in zip(self.layers, self.predict[1:]):                     # depths 1..L, a Linear each
            h = layer(h, edge)                                                        # (N, H)
            out = out + self.dropout(predict(graph_sum(h, graph, B)))                 # (B, K)
        return out


@dataclass(frozen=True)
class GpsSpec:
    """The GPS of [RGD22], the values of their configs/GPS/zinc-GPS+RWSE.yaml; one comment line each."""
    hidden: int = 64                         # H, gt.dim_hidden
    layers: int = 10                         # gt.layers
    heads: int = 4                           # gt.n_heads; it must divide hidden
    dropout: float = 0.0                     # gt.dropout: after each branch and inside the feed-forward block
    attn_dropout: float = 0.5                # gt.attn_dropout: on the attention weights
    encodings: tuple[str, ...] = ("rwpe",)   # the positional encoding (RWSE there); () gives none
    pe_dim: int = 28                         # posenc_RWSE.dim_pe: the columns of H the encoding is mapped to

    def __post_init__(self) -> None:
        check_name("encoding", self.encodings, features.ENCODINGS)
        if self.hidden < 1 or self.layers < 1 or self.heads < 1 or self.hidden % self.heads:
            raise ValueError(f"hidden >= 1, layers >= 1, heads dividing hidden: {self.hidden}, {self.layers}, "
                             f"{self.heads}")
        if self.encodings and not 0 < self.pe_dim < self.hidden:
            raise ValueError(f"0 < pe_dim < hidden with an encoding: {self.pe_dim}, {self.hidden}")
        if not (0 <= self.dropout < 1 and 0 <= self.attn_dropout < 1):
            raise ValueError(f"0 <= dropout, attn_dropout < 1: {self.dropout}, {self.attn_dropout}")

    def to_json(self) -> dict[str, Any]:
        return {"architecture": "gps", **dataclasses.asdict(self)}


class EmbedGps(nn.Module):
    """h = cat[W_x x_native, W_pe BN(x_encoding)] (H - pe_dim and pe_dim columns), or W_x x_native (H) with no
    encoding; one per kind; (n, F + k) -> (n, H).
    Operator form: affine (BN in eval mode).
    Reference: [RGD22], graphgps/encoder/kernel_pos_encoder.py (raw_norm, pe_encoder, linear_x, cat)."""

    def __init__(self, kind: str, spec: GpsSpec) -> None:
        super().__init__()
        self.n_native = len(features.NATIVE_FEATURES[kind])
        n_encoding = len(features.columns(kind, spec.encodings)) - self.n_native
        self.pe_norm = self.pe = None
        if n_encoding:
            self.pe_norm = nn.BatchNorm1d(n_encoding)
            self.pe = nn.Linear(n_encoding, spec.pe_dim)
        self.lin_x = nn.Linear(self.n_native, spec.hidden - (spec.pe_dim if n_encoding else 0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.lin_x(x[:, :self.n_native])                                          # (n, H - pe_dim)
        if self.pe is None:
            return h                                                                  # (n, H)
        return torch.cat([h, self.pe(self.pe_norm(x[:, self.n_native:]))], dim=1)    # (n, H)


class GPS(nn.Module):
    """(B, K) = head(sum-pool(GPSConv^L(embed))) on the homogeneous graph; one GPSConv:
    h_local = BN(h + dropout(GIN(h))), h_attn = BN(h + dropout(MHA(h) among the rows of one graph)),
    h = h_local + h_attn, h = BN(h + FFN(h)).
    Operator form: none (non-linear).
    Reference: [RGD22] (GPS); graphgps/layer/gps_layer.py (PyG's GPSConv runs the steps of
    GPSLayer.forward in the same order), graphgps/head/san_graph.py.
    The attention here is over all the rows of a graph, tensors and indices together; MixerAttn of the modular GNN
    attends among the tensors only: two choices of the same global mixing. A batch costs B n_max^2 (to_dense_batch pads
    every graph to the largest): TrainConfig.max_nodes and train.batches_by_size bound it."""

    def __init__(self, spec: GpsSpec, targets: tuple[str, ...]) -> None:
        super().__init__()
        check_name("target", targets, features.TARGETS)
        self.spec = spec
        self.targets = targets
        H = spec.hidden
        self.embed_tensor, self.embed_index = EmbedGps("tensor", spec), EmbedGps("index", spec)
        # their ZINC local model is GINE with Linear ReLU Linear and eps = 0; with no edge features GINE is GIN
        self.layers = nn.ModuleList([
            GPSConv(H, GINConv(mlp(H, H, H)), heads=spec.heads, dropout=spec.dropout,
                    attn_kwargs={"dropout": spec.attn_dropout}) for _ in range(spec.layers)])
        # san_graph with its default L = 2: H -> H/2 -> H/4 -> K
        self.head = nn.Sequential(nn.Linear(H, H // 2), nn.ReLU(), nn.Linear(H // 2, H // 4), nn.ReLU(),
                                  nn.Linear(H // 4, len(targets)))

    def forward(self, batch: Batch) -> torch.Tensor:
        graph_t, graph_i, B = batch["tensor"].batch, batch["index"].batch, batch.num_graphs
        edge = batch["tensor", "carries", "index"].edge_index                         # (2, E)
        h, edge, graph = to_homogeneous(self.embed_tensor(batch["tensor"].x), self.embed_index(batch["index"].x),
                                        edge, graph_t, graph_i)                       # (N, H), (2, 2E), (N,)
        for layer in self.layers:
            h = layer(h, edge, graph)                                                 # (N, H)
        return self.head(graph_sum(h, graph, B))                                      # (B, K)


Spec = GnnSpec | GinSpec | GpsSpec
SPEC_CLASSES: dict[str, type[Spec]] = {"gnn": GnnSpec, "gin": GinSpec, "gps": GpsSpec}
MODEL_CLASSES: dict[type[Spec], type[nn.Module]] = {GnnSpec: GNN, GinSpec: GIN, GpsSpec: GPS}


def build(spec: Spec, targets: tuple[str, ...]) -> nn.Module:
    """The network of a spec: GNN for a GnnSpec, GIN for a GinSpec, GPS for a GpsSpec."""
    if type(spec) not in MODEL_CLASSES:
        raise TypeError(f"no network for a {type(spec).__name__}; valid: {[s.__name__ for s in MODEL_CLASSES]}")
    return MODEL_CLASSES[type(spec)](spec, targets)


def spec_from_json(d: dict[str, Any]) -> Spec:
    """The spec of any architecture from its to_json(); ValueError if "architecture" is missing or unknown. JSON turns
    tuples into lists: a list is read back as a tuple, and GnnSpec's layers as LayerSpecs."""
    if d.get("architecture") not in SPEC_CLASSES:
        raise ValueError(f"unknown architecture {d.get('architecture')!r}; valid: {list(SPEC_CLASSES)}")
    cls = SPEC_CLASSES[d["architecture"]]
    values = {}
    for field in dataclasses.fields(cls):
        value = d[field.name]
        if cls is GnnSpec and field.name == "layers":
            value = tuple(LayerSpec(**layer) for layer in value)
        elif isinstance(value, list):
            value = tuple(value)
        values[field.name] = value
    return cls(**values)


def tensor_hops(spec: Spec) -> int:
    """The tensor hops a model sees: one per Layer of the GNN; GIN and GPS read the incidence graph as one graph,
    where a tensor hop is two layers."""
    return len(spec.layers) if isinstance(spec, GnnSpec) else max(spec.layers // 2, 1)


# === 4. models ==========================================================================

# The comparison set. The main runs use the first eight rows: the two references as published, then the incidence GNN
# with one change per row, then all the changes together. The last four are for ablations only. The rows are not
# matched in size (with every target, GIN has about 0.13 M parameters, GPS 0.42 M, the incidence GNN 0.53-0.74 M:
# one head per target and weights per kind): script 05 prints the count of each run.
_EVERY_LAYER = len(GnnSpec().layers)       # 6, the depth of GnnSpec

MODELS: dict[str, Spec] = {
    "gin": GinSpec(),                                            # reference 1 as published: no encoding [XHLJ19]
    "gin_rwpe": GinSpec(encodings=("rwpe",)),                    # reference 1 + rwpe: what the encoding buys [DLL22]
    "gps": GpsSpec(),                                            # reference 2 as published, RWSE = rwpe [RGD22]
    "base": GnnSpec(),                                         # the incidence GNN: sum, mlp, weights per kind, rwpe
    "vn": GnnSpec(layers=(LayerSpec(mixer="vn"),) * _EVERY_LAYER),           # + a mean-field (virtual node) mixer
    "lowrank": GnnSpec(layers=(LayerSpec(mixer="lowrank"),) * _EVERY_LAYER),  # + the rank-4 global channel
    "balls": GnnSpec(encodings=("rwpe", "balls")),             # + the ball-size encoding
    "ours": GnnSpec(layers=(LayerSpec(mixer="lowrank"),) * _EVERY_LAYER,
                      encodings=("rwpe", "balls")),              # lowrank mixer + both encodings
    "plain": GnnSpec(encodings=()),                            # ablation: base without any encoding
    "allset_attn": GnnSpec(layers=(LayerSpec(half_step="attn"),) * _EVERY_LAYER),     # ablation: attention half-steps
    "sheaf2": GnnSpec(layers=(LayerSpec(half_step="sheaf", sheaf_dim=2),) * _EVERY_LAYER),  # ablation: sheaf, d = 2
    "adgn": GnnSpec(layers=(LayerSpec(update="antisym"),) * _EVERY_LAYER),   # ablation: antisymmetric updates
}


def model_spec(name: str) -> Spec:
    """The spec of a MODELS row; ValueError listing the valid names."""
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; valid: {list(MODELS)}")
    return MODELS[name]
