"""What one layer is made of: the half-steps, the updates, the mixers, the readout.

One component goes in as a bipartite graph (features.py): tensor rows h_t (T, H), index rows h_i (I, H), and edge
(2, E), the incidences, tensor row edge[0] and index row edge[1]. One Layer moves information tensors -> indices ->
tensors (two half-steps, each followed by an update), so one Layer is one hop between tensors; a mixer at its end
carries information farther than one hop. A batch of B graphs is one disconnected graph; graph_t (T,) and graph_i (I,)
say which graph each tensor row and each index row belongs to.

H = `hidden`, the argument of every unit: the number of features of a node state, the same for tensors and indices.
features.py gives the rows x_tensor (T, F_t + k) and x_index (I, F_i + k); the model's first Linear maps both to H, and
every unit here keeps H.

A state h (n, H) has two axes, and each unit mixes along one of them:
- a half-step mixes rows (nodes) along the edges: each receiver collects from its neighbours only, msg = A h;
- an update mixes the columns (features) of each row on its own: the same mlp on every row, no row sees another;
- a mixer mixes rows across the whole graph: every node of a graph sees every other in one step.
Half-step and update are the hopping term and the on-site non-linearity of a lattice model; the mixer is a mean field
(vn), an all-to-all coupling among the tensors (attn) or a coupling of rank m among all rows (lowrank). The Linear
maps inside a half-step or a mixer (w_query, lin_t, ...) act on the columns, row by row, like an update.

Reading order:
1. check_name, mlp, mlp_bn;
2. the half-steps (scatter_softmax and transport, each right above its user) and HALF_STEPS;
3. the updates (ANTISYM_STEP, ANTISYM_DAMPING; UpdateGin last) and UPDATES;
4. graph_sum, graph_mean, the mixers (to_padded right above MixerAttn; MixerLowRank last) and MIXERS;
5. LayerSpec, Layer;
6. READOUTS, graph_max, pool: the rows of each graph to one vector;
7. to_homogeneous: the incidence graph with one kind of node, for the reference models of gnns.py.

Plain torch, no PyG. Each unit has a three-line docstring: the formula with array shapes, the operator form (one line;
"none" for a non-linear step), the reference. Unknown names are a ValueError that lists the valid ones.
The details: docs/layers.md.
"""
from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# === 1. names and the building block ====================================================

def check_name(what: str, names: Collection[str], valid: Collection[str]) -> None:
    """ValueError if one of names is not in valid, listing the valid ones."""
    unknown = [n for n in names if n not in valid]
    if unknown:
        raise ValueError(f"unknown {what} {unknown}; valid: {list(valid)}")


def mlp(n_in: int, n_out: int, inner: int) -> nn.Sequential:
    """y = W2 relu(W1 x + b1) + b2, W1 (inner, n_in), W2 (n_out, inner); (n, n_in) -> (n, n_out): the building block.
    Operator form: none (the ReLU is the non-linear step).
    Reference: the multilayer perceptron [RHW86]."""
    return nn.Sequential(nn.Linear(n_in, inner), nn.ReLU(), nn.Linear(inner, n_out))


def mlp_bn(hidden: int) -> nn.Sequential:
    """y = relu(BN(W2 relu(BN(W1 x)))), W1, W2 (H, H); (n, H) -> (n, H): GIN's mlp.
    Operator form: none (ReLU; BatchNorm uses the statistics of the batch in training).
    Reference: [XHLJ19] (GIN), eq. 4.1; the second BatchNorm and ReLU are those of their code."""
    return nn.Sequential(nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU())


# === 2. half-steps ======================================================================

# A half-step sends along every edge of the bipartite graph. Its E edges are the incidences, the nonzeros of the
# incidence matrix B (T, I): edge[0] holds their rows (tensors), edge[1] their columns (indices), so E = nnz(B), the
# sum of the ranks; not the number of bonds of H. h_src (n_src, H) are the states of the senders, h_dst (n_dst, H)
# those of the receivers, src, dst (E,) the sender row and receiver row of each edge. Layer calls it twice: tensors
# -> indices (src = edge[0], dst = edge[1]) and indices -> tensors (swapped). It returns msg (n_dst, msg_dim), the
# message of every receiver, which the update merges into its state. "The edges of d" below: those with dst[e] = d.

class HalfStepSum(nn.Module):
    """msg[d] = sum over the edges e that end at d (dst[e] = d) of h_src[src[e]]; (n_src, H) -> (n_dst, H).
    Operator form: msg = A h_src, A the (n_dst, n_src) incidence counts (linear).
    Reference: [ZKR17] (Deep Sets); [CPPM22] (AllSet)."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.msg_dim = hidden

    def forward(self, h_dst: torch.Tensor, h_src: torch.Tensor, dst: torch.Tensor, src: torch.Tensor,
                Q: torch.Tensor | None = None) -> torch.Tensor:
        # out.index_add_(0, dst, rows) does out[dst[e]] += rows[e] for every e in one call: the rows of the edges that
        # end at the same receiver are summed into its row (a scatter-sum). index_reduce_(0, dst, rows, "amax") is the
        # same with the maximum in place of the sum; include_self=False leaves the starting value of out out of it.
        msg = torch.zeros(h_dst.shape[0], h_src.shape[1], dtype=h_src.dtype, device=h_src.device)  # (n_dst, H)
        return msg.index_add_(0, dst, h_src[src])                                                   # (n_dst, H)


def scatter_softmax(score: torch.Tensor, group: torch.Tensor, n_groups: int) -> torch.Tensor:
    """(E, ...) -> (E, ...): exp(s_e - m_g) / Z_g over the entries e of each group g = group[e], column by column.
    m_g, the largest s_e of g, keeps exp from overflowing and cancels in the ratio; Z_g is the partition function.
    Shared by the attention half-step and the low-rank mixer: both weigh the entries of a group like Boltzmann
    weights."""
    score_max = torch.full((n_groups, *score.shape[1:]), -torch.inf, dtype=score.dtype, device=score.device)
    score_max = score_max.index_reduce_(0, group, score, "amax", include_self=False)    # (n_groups, ...) m_g
    exp_score = torch.exp(score - score_max[group])                                     # (E, ...) exp(s_e - m_g)
    partition = torch.zeros(n_groups, *score.shape[1:], dtype=score.dtype, device=score.device)
    partition = partition.index_add_(0, group, exp_score)                               # (n_groups, ...) Z_g
    return exp_score / partition[group]                                                 # (E, ...)


class HalfStepAttn(nn.Module):
    """s_e = w_score . leaky_relu(w_query h_dst[dst_e] + w_key h_src[src_e]); alpha_e = exp(s_e - m_d) / Z_d over the
    edges of d (Boltzmann weights; m_d, the largest s_e of d, keeps exp from overflowing and cancels in the ratio);
    msg_d = cat[sum_e alpha_e h_src[src_e], log(1 + n_d)], n_d the number of senders of d (a weighted mean forgets it);
    -> (n_dst, H + 1).
    Operator form: none (the attention weights depend on the states).
    Reference: [BAY22] (GATv2); [CPPM22] (AllSetTransformer)."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.msg_dim = hidden + 1
        self.w_query = nn.Linear(hidden, hidden, bias=False)      # the receiver asks (the query of attention [VSP17])
        self.w_key = nn.Linear(hidden, hidden, bias=False)        # the sender answers (the key); the value is h_src
        # a learnt vector a (H,), not a scalar: a dot product with it turns the (H,) row of an edge into its score
        self.w_score = nn.Parameter(torch.randn(hidden) / math.sqrt(hidden))

    def forward(self, h_dst: torch.Tensor, h_src: torch.Tensor, dst: torch.Tensor, src: torch.Tensor,
                Q: torch.Tensor | None = None) -> torch.Tensor:
        n_dst = h_dst.shape[0]
        score = F.leaky_relu(self.w_query(h_dst)[dst] + self.w_key(h_src)[src], 0.2) @ self.w_score      # (E,) s_e
        attention = scatter_softmax(score, dst, n_dst)                                    # (E,) alpha_e
        msg = torch.zeros(n_dst, h_src.shape[1], dtype=h_src.dtype, device=h_src.device)
        msg = msg.index_add_(0, dst, attention[:, None] * h_src[src])                    # (n_dst, H)
        n_senders = torch.zeros(n_dst, dtype=score.dtype, device=score.device)
        n_senders = n_senders.index_add_(0, dst, torch.ones_like(score))                  # (n_dst,) n_d
        return torch.cat([msg, torch.log1p(n_senders)[:, None]], dim=1)                  # (n_dst, H + 1)


def transport(angles_net: nn.Module, h_t: torch.Tensor, h_i: torch.Tensor, edge: torch.Tensor,
              d: int) -> torch.Tensor:
    """Q_e = matrix_exp(S_e - S_e^T), S_e strictly upper triangular from angles_net(cat[h_t[e0], h_i[e1]]); (E, d, d).
    Operator form: none (Q depends on the states); for d = 2 one angle per incidence, a Peierls phase.
    Reference: [BDC22] (neural sheaf diffusion); Q = exp of an antisymmetric matrix is orthogonal."""
    angles = angles_net(torch.cat([h_t[edge[0]], h_i[edge[1]]], dim=1))           # (E, d(d-1)/2)
    rows, cols = torch.triu_indices(d, d, offset=1, device=angles.device)
    S = torch.zeros(angles.shape[0], d, d, dtype=angles.dtype, device=angles.device)
    S[:, rows, cols] = angles                                                      # strictly upper triangular
    return torch.linalg.matrix_exp(S - S.transpose(1, 2))                         # (E, d, d), orthogonal


class HalfStepSheaf(nn.Module):
    """h is read as (n, H/d, d); msg[d'] = sum over its edges of Q_e h_src[src_e], Q_e (d, d) orthogonal (from
    transport, already transposed by the Layer for the index -> tensor half-step).
    Operator form: H = sum over incidences of Q_e (x) 1 (a connection Laplacian-type operator).
    Reference: [BDC22] (neural sheaf diffusion); Q = exp of an antisymmetric matrix."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.msg_dim = hidden

    def forward(self, h_dst: torch.Tensor, h_src: torch.Tensor, dst: torch.Tensor, src: torch.Tensor,
                Q: torch.Tensor | None = None) -> torch.Tensor:
        if Q is None:
            raise ValueError("the 'sheaf' half-step needs the transport Q (E, d, d)")
        E, d = src.shape[0], Q.shape[-1]
        stalks = h_src[src].reshape(E, -1, d)                               # (E, H/d, d)
        moved = torch.einsum("eab,ecb->eca", Q, stalks).reshape(E, -1)   # (E, H): Q_e h
        msg = torch.zeros(h_dst.shape[0], h_src.shape[1], dtype=h_src.dtype, device=h_src.device)
        return msg.index_add_(0, dst, moved)                                     # (n_dst, H)


HALF_STEPS: dict[str, type[nn.Module]] = {"sum": HalfStepSum, "attn": HalfStepAttn, "sheaf": HalfStepSheaf}


# === 3. updates =========================================================================

# An update merges the message into the receiver's own state: h (n, H) and msg (n, M) -> the new h (n, H).

class UpdateMlp(nn.Module):
    """h <- LayerNorm(h + mlp(cat[h, msg])); h (n, H), msg (n, M) -> (n, H).
    Operator form: none (the mlp is non-linear).
    Reference: residual networks [HZRS16] with LayerNorm [BKH16]."""

    def __init__(self, hidden: int, msg_dim: int) -> None:
        super().__init__()
        self.net = mlp(hidden + msg_dim, hidden, hidden)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h: torch.Tensor, msg: torch.Tensor) -> torch.Tensor:
        return self.norm(h + self.net(torch.cat([h, msg], dim=1)))                 # (n, H)


# One update is the forward Euler step, time step eps, of dh/dt = M h, M = W - W^T - gamma 1 (tanh and msg aside).
# W - W^T has imaginary eigenvalues i mu, so M has i mu - gamma: the exact flow multiplies each mode by
# exp((i mu - gamma) t), whose modulus exp(-gamma t) always decays. The Euler step multiplies it by
# z = 1 + eps (i mu - gamma) per layer, z^L after L layers: the phase of z only rotates the mode, |z| decides whether
# it grows (|z| > 1) or decays with depth. Without damping |1 + i eps mu| > 1, Euler's own growth; gamma must beat it,
# and the fastest modes (large |mu|) need the smallest step.
ANTISYM_STEP = 0.1       # eps, the Euler step: small, so one update moves h a little
ANTISYM_DAMPING = 0.1    # gamma: the decay of the exact flow, against the growth of the Euler step


class UpdateAntisym(nn.Module):
    """h <- h + eps tanh(h (W - W^T - gamma 1)^T + lin(msg)), eps = ANTISYM_STEP, gamma = ANTISYM_DAMPING, no
    normalisation; (n, H).
    Operator form: h' = h + eps tanh((W - W^T - gamma 1) h + C msg): a damped antisymmetric flow.
    Reference: [GBG23] (anti-symmetric deep graph networks)."""

    def __init__(self, hidden: int, msg_dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(hidden, hidden) / math.sqrt(hidden))
        self.lin = nn.Linear(msg_dim, hidden)
        self.register_buffer("eye", torch.eye(hidden))

    def forward(self, h: torch.Tensor, msg: torch.Tensor) -> torch.Tensor:
        flow = self.weight - self.weight.T - ANTISYM_DAMPING * self.eye        # (H, H)
        return h + ANTISYM_STEP * torch.tanh(h @ flow.T + self.lin(msg))          # (n, H)


# GIN's update, for a Layer of the modular GNN; gnns.GIN calls PyG's GINConv with the same mlp_bn. BatchNorm
# normalises each column over all the rows of a batch: in training the output of a graph depends on the graphs batched
# with it (in eval mode the running statistics are fixed and it does not).

class UpdateGin(nn.Module):
    """h <- mlp_bn((1 + eps) h + msg), eps learnt (0 at the start), mlp_bn = Linear BatchNorm ReLU Linear BatchNorm
    ReLU; h (n, H), msg (n, H) -> (n, H).
    Operator form: none (the mlp is non-linear); with msg = A h its argument is ((1 + eps) 1 + A) h.
    Reference: [XHLJ19] (GIN), eq. 4.1; the second BatchNorm and ReLU are those of their code."""

    def __init__(self, hidden: int, msg_dim: int) -> None:
        super().__init__()
        if msg_dim != hidden:
            raise ValueError(f"update 'gin' adds msg to h: msg_dim must equal hidden, {msg_dim} != {hidden}")
        self.eps = nn.Parameter(torch.zeros(()))
        self.net = mlp_bn(hidden)

    def forward(self, h: torch.Tensor, msg: torch.Tensor) -> torch.Tensor:
        return self.net((1 + self.eps) * h + msg)                                  # (n, H)


UPDATES: dict[str, type[nn.Module]] = {"mlp": UpdateMlp, "antisym": UpdateAntisym, "gin": UpdateGin}


# === 4. mixers ==========================================================================

# A Layer moves information one hop, so L layers see L hops (a 32 x 32 lattice has diameter 62). A mixer, at the end of
# every Layer, lets the nodes of one graph exchange information beyond that: it mixes across the nodes of a graph, not
# across features. It takes h_t (T, H), h_i (I, H), the virtual node's state g (B, H), graph_t (T,) and graph_i (I,),
# the graph of each row, and B; it returns the new (h_t, h_i, g). g is zero before the first Layer and is carried from
# Layer to Layer: a memory of what the graph looked like at the depths before.

def graph_sum(h: torch.Tensor, graph: torch.Tensor, n_graphs: int) -> torch.Tensor:
    """(n, H) -> (n_graphs, H): the sum of the rows of each graph (GIN's readout)."""
    return torch.zeros(n_graphs, h.shape[1], dtype=h.dtype, device=h.device).index_add_(0, graph, h)


def graph_mean(h: torch.Tensor, graph: torch.Tensor, n_graphs: int) -> torch.Tensor:
    """(n, H) -> (n_graphs, H): the mean of the rows of each graph."""
    total = graph_sum(h, graph, n_graphs)
    ones = torch.ones(h.shape[0], dtype=h.dtype, device=h.device)
    count = torch.zeros(n_graphs, dtype=h.dtype, device=h.device).index_add_(0, graph, ones)
    return total / count.clamp(min=1)[:, None]


class MixerNone(nn.Module):
    """h_t, h_i, g unchanged.
    Operator form: the identity.
    Reference: plain message passing [GSR17]."""

    def __init__(self, hidden: int, spec: LayerSpec) -> None:
        super().__init__()

    def forward(self, h_t: torch.Tensor, h_i: torch.Tensor, g: torch.Tensor, graph_t: torch.Tensor,
                graph_i: torch.Tensor, n_graphs: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return h_t, h_i, g


class MixerVirtualNode(nn.Module):
    """g <- LayerNorm(g + mlp(cat[g, mean of h_t, mean of h_i over the graph])), (B, H);
    h_t <- h_t + lin_t(g)[graph_t], h_i <- h_i + lin_i(g)[graph_i]; (T, H), (I, H) -> same.
    Operator form: none (mlp); the means make it global: every node sees every other in one step, at cost O(T + I).
    Reference: [GSR17] (virtual node); [CHYW23] (on the connection between MPNN and graph transformer)."""

    def __init__(self, hidden: int, spec: LayerSpec) -> None:
        super().__init__()
        self.net = mlp(3 * hidden, hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.lin_t = nn.Linear(hidden, hidden)
        self.lin_i = nn.Linear(hidden, hidden)

    def forward(self, h_t: torch.Tensor, h_i: torch.Tensor, g: torch.Tensor, graph_t: torch.Tensor,
                graph_i: torch.Tensor, n_graphs: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean_t = graph_mean(h_t, graph_t, n_graphs)                                  # (B, H)
        mean_i = graph_mean(h_i, graph_i, n_graphs)                                  # (B, H)
        g = self.norm(g + self.net(torch.cat([g, mean_t, mean_i], dim=1)))           # (B, H)
        h_t = h_t + self.lin_t(g)[graph_t]                                           # (T, H): each row, its graph's g
        h_i = h_i + self.lin_i(g)[graph_i]                                           # (I, H)
        return h_t, h_i, g


def to_padded(h: torch.Tensor, graph: torch.Tensor,
              n_graphs: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """h (n, H), its rows graph by graph (as PyG batches them) -> padded (B, n_max, H), pad (B, n_max) bool (True on
    the padding), pos (n,): row r of h sits at padded[graph[r], pos[r]]. Attention needs the rows of one graph side by
    side; within a graph the rows keep their order in h."""
    count = torch.bincount(graph, minlength=n_graphs)                                  # (B,) rows per graph
    start = torch.cumsum(count, 0) - count                                             # (B,) first row of each graph
    pos = torch.arange(h.shape[0], device=h.device) - start[graph]                     # (n,) position inside its graph
    n_max = int(count.max())
    padded = torch.zeros(n_graphs, n_max, h.shape[1], dtype=h.dtype, device=h.device)
    padded[graph, pos] = h                                                             # (B, n_max, H)
    pad = torch.arange(n_max, device=h.device)[None, :] >= count[:, None]              # (B, n_max)
    return padded, pad, pos


MIXER_ATTN_HEADS = 4      # few heads: each keeps H / 4 = 16 dimensions at the default width


class MixerAttn(nn.Module):
    """h_t <- LayerNorm(h_t + MHA(h_t, h_t, h_t)) among the tensors of ONE graph (padded, key_padding_mask); (T, H).
    Tensors only: attention costs O(n^2) per graph, and a graph can have many more indices than tensors.
    Operator form: none (softmax attention: every tensor sees every other in one step).
    Reference: [RGD22] (GPS: general, powerful, scalable graph transformer); [VSP17]."""

    def __init__(self, hidden: int, spec: LayerSpec) -> None:
        super().__init__()
        if hidden % MIXER_ATTN_HEADS:
            raise ValueError(f"mixer 'attn' uses {MIXER_ATTN_HEADS} heads: "
                             f"hidden = {hidden} must be a multiple of {MIXER_ATTN_HEADS}")
        self.attn = nn.MultiheadAttention(hidden, MIXER_ATTN_HEADS, batch_first=True)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h_t: torch.Tensor, h_i: torch.Tensor, g: torch.Tensor, graph_t: torch.Tensor,
                graph_i: torch.Tensor, n_graphs: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        padded, pad, pos = to_padded(h_t, graph_t, n_graphs)                         # (B, T_max, H), (B, T_max), (T,)
        out, _ = self.attn(padded, padded, padded, key_padding_mask=pad, need_weights=False)
        return self.norm(h_t + out[graph_t, pos]), h_i, g                              # (T, H), (I, H), (B, H)


class MixerLowRank(nn.Module):
    """A coupling of rank m among all the rows of one graph, tensors and indices: m learnt probes each collect one
    summary of the graph (weight_in, a softmax over the rows of the graph), then every row takes back a mix of the m
    summaries of its graph (weight_out, a softmax over the m summaries):
        summary_j = sum_r weight_in_rj value_in(h_r),  h_r <- LayerNorm(h_r + sum_j weight_out_rj value_out(summary_j)).
    A learnt vector marks a row as tensor or index before both steps; g passes unchanged.
    Operator form: row r couples to row r' through sum_j weight_out_rj weight_in_r'j, a matrix of rank at most m.
    Cost O((T + I) m H) per layer, no padding. m = 1 with uniform weights is the mean field of MixerVirtualNode; m = the
    number of rows would allow full attention.
    Reference: [LLK19] (Set Transformer, induced set attention); [JGB21] (Perceiver)."""

    def __init__(self, hidden: int, spec: LayerSpec) -> None:
        super().__init__()
        self.probes = nn.Parameter(torch.randn(spec.rank, hidden) / math.sqrt(hidden))    # (m, H): what each looks for
        self.kind_tensor = nn.Parameter(torch.zeros(hidden))                              # (H,): added to tensor rows
        self.kind_index = nn.Parameter(torch.zeros(hidden))                               # (H,): added to index rows
        self.key_in, self.value_in = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)
        self.query_out, self.key_out = nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)
        self.value_out = nn.Linear(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h_t: torch.Tensor, h_i: torch.Tensor, g: torch.Tensor, graph_t: torch.Tensor,
                graph_i: torch.Tensor, n_graphs: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        H, m = h_t.shape[1], self.probes.shape[0]
        h = torch.cat([h_t, h_i])                                                       # (n, H), n = T + I
        graph = torch.cat([graph_t, graph_i])                                           # (n,): row -> graph
        marked = torch.cat([h_t + self.kind_tensor, h_i + self.kind_index])             # (n, H)
        # step in: probe j weighs the rows of each graph like Boltzmann weights; 1/sqrt(H) keeps the scores of order 1
        score_in = self.key_in(marked) @ self.probes.T / math.sqrt(H)                   # (n, m)
        weight_in = scatter_softmax(score_in, graph, n_graphs)                          # (n, m): sums to 1 per graph
        contribution = weight_in[:, :, None] * self.value_in(marked)[:, None, :]        # (n, m, H)
        summary = torch.zeros(n_graphs, m, H, dtype=h.dtype, device=h.device)
        summary = summary.index_add_(0, graph, contribution)                            # (B, m, H)
        # step out: each row weighs the m summaries of its own graph
        key = self.key_out(summary)[graph]                                              # (n, m, H)
        score_out = (self.query_out(marked)[:, None, :] * key).sum(2) / math.sqrt(H)    # (n, m)
        weight_out = torch.softmax(score_out, dim=1)                                    # (n, m): sums to 1 per row
        taken = (weight_out[:, :, None] * self.value_out(summary)[graph]).sum(1)        # (n, H)
        h = self.norm(h + taken)                                                        # (n, H)
        return h[:len(h_t)], h[len(h_t):], g                                            # (T, H), (I, H), (B, H)


MIXERS: dict[str, type[nn.Module]] = {"none": MixerNone, "vn": MixerVirtualNode, "attn": MixerAttn,
                                      "lowrank": MixerLowRank}


# === 5. the layer =======================================================================

@dataclass(frozen=True)
class LayerSpec:
    """Which units make one Layer; every field has a default and one comment line."""
    half_step: str = "sum"     # "sum" | "attn" | "sheaf", the same kind in both directions
    update: str = "mlp"        # "mlp" | "antisym" | "gin"
    sheaf_dim: int = 2         # stalk dimension d, used by "sheaf"; it must divide hidden
    mixer: str = "none"        # "none" | "vn" | "attn" | "lowrank", at the end of the Layer
    rank: int = 4              # m, the number of probes of mixer "lowrank"

    def __post_init__(self) -> None:
        check_name("half_step", [self.half_step], HALF_STEPS)
        check_name("update", [self.update], UPDATES)
        check_name("mixer", [self.mixer], MIXERS)
        if self.half_step == "sheaf" and self.sheaf_dim < 2:
            raise ValueError(f"half_step 'sheaf' needs sheaf_dim >= 2, not {self.sheaf_dim}")
        if self.mixer == "lowrank" and self.rank < 1:
            raise ValueError(f"mixer 'lowrank' needs rank >= 1, not {self.rank}")


class Layer(nn.Module):
    """One hop between tensors: transport (if sheaf), index half-step + update, tensor half-step + update, mixer.
    h_i <- U_i(h_i, M_i(h_i, h_t)); h_t <- U_t(h_t, M_t(h_t, h_i)); (h_t, h_i, g) <- mixer; (T, H), (I, H), (B, H).
    Operator form: composed of the operators of its units.
    Reference: AllSet [CPPM22] message passing on the incidence of a hypergraph."""

    def __init__(self, hidden: int, spec: LayerSpec) -> None:
        super().__init__()
        self.msg_to_index = HALF_STEPS[spec.half_step](hidden)
        self.msg_to_tensor = HALF_STEPS[spec.half_step](hidden)
        self.update_index = UPDATES[spec.update](hidden, self.msg_to_index.msg_dim)
        self.update_tensor = UPDATES[spec.update](hidden, self.msg_to_tensor.msg_dim)
        # sheaf: one Q per incidence serves both half-steps (Q there, Q^T back), so the Layer holds the net of its
        # angles; the last layer at zero makes Q the identity at the start
        self.d = spec.sheaf_dim
        self.angles_net = None
        if spec.half_step == "sheaf":
            if hidden % self.d:
                raise ValueError(f"half_step 'sheaf' needs sheaf_dim dividing hidden: "
                                 f"sheaf_dim = {self.d}, hidden = {hidden}")
            self.angles_net = mlp(2 * hidden, self.d * (self.d - 1) // 2, hidden)
            nn.init.zeros_(self.angles_net[-1].weight)
            nn.init.zeros_(self.angles_net[-1].bias)
        self.mixer = MIXERS[spec.mixer](hidden, spec)

    def forward(self, h_t: torch.Tensor, h_i: torch.Tensor, g: torch.Tensor, edge: torch.Tensor,
                graph_t: torch.Tensor, graph_i: torch.Tensor,
                n_graphs: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        Q = Q_back = None
        if self.angles_net is not None:
            Q = transport(self.angles_net, h_t, h_i, edge, self.d)                     # (E, d, d)
            Q_back = Q.transpose(1, 2)                                                  # Q^T for index -> tensor
        msg_i = self.msg_to_index(h_i, h_t, edge[1], edge[0], Q)              # (I, M): indices collect from tensors
        h_i = self.update_index(h_i, msg_i)                                         # (I, H)
        msg_t = self.msg_to_tensor(h_t, h_i, edge[0], edge[1], Q_back)        # (T, M): tensors collect from indices
        h_t = self.update_tensor(h_t, msg_t)                                        # (T, H)
        return self.mixer(h_t, h_i, g, graph_t, graph_i, n_graphs)                  # (T, H), (I, H), (B, H)


# === 6. the readout =====================================================================

# After the Layers every row has its own state; a target is one number per graph. The readout reduces the rows of each
# graph to one vector of fixed size, the same for any number of rows and any order of them.

READOUTS = ("mean", "max")


def graph_max(h: torch.Tensor, graph: torch.Tensor, n_graphs: int) -> torch.Tensor:
    """(n, H) -> (n_graphs, H): the largest entry of each column over the rows of each graph (0 if none)."""
    top = torch.zeros(n_graphs, h.shape[1], dtype=h.dtype, device=h.device)
    return top.index_reduce_(0, graph, h, "amax", include_self=False)


def pool(h_t: torch.Tensor, h_i: torch.Tensor, graph_t: torch.Tensor, graph_i: torch.Tensor, n_graphs: int,
         reductions: tuple[str, ...]) -> torch.Tensor:
    """cat[r of h_t, r of h_i for each r in reductions (READOUTS), log n_tensors, log n_indices];
    (B, 2 len(reductions) H + 2).
    Operator form: none (max); mean and max are invariant under a permutation of the rows of a graph.
    Reference: [ZKR17] (Deep Sets); [XHLJ19] (GIN readout)."""
    parts = []
    for reduction in reductions:
        reduce = graph_mean if reduction == "mean" else graph_max
        parts.append(reduce(h_t, graph_t, n_graphs))                                   # (B, H)
        parts.append(reduce(h_i, graph_i, n_graphs))                                   # (B, H)
    # a mean forgets the number of rows: log n gives it back
    for graph in (graph_t, graph_i):
        count = torch.bincount(graph, minlength=n_graphs).to(h_t.dtype)               # (B,) rows per graph
        parts.append(torch.log(count.clamp(min=1))[:, None])                          # (B, 1)
    return torch.cat(parts, dim=1)


# === 7. the incidence graph as a homogeneous graph =======================================

# A graph model built for one kind of node (GIN, GPS) reads the bipartite graph, the Levi graph of the hypergraph, as a
# homogeneous graph: one kind of node, N = T + I rows, every incidence an edge both ways (heterogeneous ->
# homogeneous, as PyG's HeteroData.to_homogeneous). One hop there is a half-step here, so a hop between tensors is two
# hops; which rows are tensors the model knows only from the embedding, one Linear per kind (the node-type encoding).
# Their layers are PyG's (gnns.py); this module stays plain torch.

def to_homogeneous(h_t: torch.Tensor, h_i: torch.Tensor, edge: torch.Tensor, graph_t: torch.Tensor,
                   graph_i: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """h (N, H), graph (N,): the rows graph by graph, in each graph its tensor rows then its index rows, as PyG batches
    one kind (to_dense_batch in GPSConv needs that order); edge (2, 2E), row 0 the sender and row 1 the receiver, the
    E incidences tensor -> index then index -> tensor, renumbered to the rows of h.
    Operator form: the adjacency [[0, B], [B^T, 0]] of the Levi graph, B (T, I) the incidence matrix, rows permuted.
    Reference: [Lev42] (the incidence graph); [CPPM22] (AllSet: a hypergraph read through it)."""
    tensor, index = edge[0], edge[1] + h_t.shape[0]                              # (E,), (E,) rows of cat[h_t, h_i]
    one_edge = torch.stack([torch.cat([tensor, index]), torch.cat([index, tensor])])       # (2, 2E)
    graph = torch.cat([graph_t, graph_i])                                        # (N,) all tensors, then all indices
    # a stable sort on graph keeps, inside each graph, the tensors before the indices
    order = torch.argsort(graph, stable=True)                                    # (N,) new row j is old row order[j]
    new = torch.empty_like(order)
    new[order] = torch.arange(order.shape[0], device=order.device)               # (N,) old row r is new row new[r]
    return torch.cat([h_t, h_i])[order], new[one_edge], graph[order]             # (N, H), (2, 2E), (N,)
