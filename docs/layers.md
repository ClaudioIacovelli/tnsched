# layers: the units of one layer

A component goes in as its incidence graph: one node per tensor, one node per index, one edge per incidence (an index
joins every tensor that carries it, so a hyperedge is one index node). The model keeps one state per node, `h_t`
(T, H) for the tensors and `h_i` (I, H) for the indices, and one per graph, `g` (B, H). A batch of B components is one
disconnected graph; `graph_t` and `graph_i` say which graph each row belongs to.

One `Layer` is one hop between tensors, in four steps:

    transport (sheaf only) -> index half-step + update -> tensor half-step + update -> mixer

A half-step moves information along the edges (the hopping term of a lattice model), an update acts on each row on
its own (the on-site non-linearity), a mixer couples the rows of a whole graph at once. Each unit is chosen by name in
a `LayerSpec`, so a model is a list of names, one `LayerSpec` per depth (gnns.py).

## The units
| kind | name | what it does | reference |
|---|---|---|---|
| half-step | `sum` | msg = A h: the sum over the senders of each receiver | [ZKR17], [CPPM22] |
| half-step | `attn` | a softmax over the senders of each receiver (scores as in GATv2), and log(1 + number of senders) | [BAY22], [CPPM22] |
| half-step | `sheaf` | h read as H/d vectors of dimension d, each moved by an orthogonal Q_e = exp(S - S^T) per incidence | [BDC22] |
| update | `mlp` | h <- LayerNorm(h + mlp(cat[h, msg])) | [HZRS16], [BKH16] |
| update | `antisym` | h <- h + eps tanh((W - W^T - gamma 1) h + C msg): a damped antisymmetric flow | [GBG23] |
| update | `gin` | h <- mlp_bn((1 + eps) h + msg), GIN's update | [XHLJ19] |
| mixer | `none` | nothing: plain message passing | [GSR17] |
| mixer | `vn` | a virtual node: g reads the means of h_t and h_i, every node reads g back | [GSR17], [CHYW23] |
| mixer | `attn` | multi-head attention among the tensors of one graph (padded) | [RGD22], [VSP17] |
| mixer | `lowrank` | m learnt probes each collect one summary of the graph; every row takes back a mix of the m summaries | [LLK19], [JGB21] |

`LayerSpec` fields: `half_step`, `update`, `mixer`, `sheaf_dim` (d, for `sheaf`), `rank` (m, for `lowrank`). The
same half-step kind runs in both directions, with separate weights for each direction and each update.

Each unit's docstring has three lines: the formula with array shapes, the operator form (linear, or "none" for a
non-linear step), the reference. The attention half-step and the low-rank mixer weigh entries with Boltzmann
weights, exp(s - m) / Z, through `scatter_softmax`; the largest score m is subtracted so exp does not overflow. With
`sheaf`, one Q per incidence serves both half-steps (Q towards the index, Q^T back); the net that gives its angles
ends in a layer set to zero, so Q starts as the identity.

## Costs
- `sum`, `attn`, `sheaf`, `vn`, `lowrank`: linear in the number of incidences and nodes, no padding.
- `attn` mixer: quadratic in the number of tensors of a graph, and every graph of a batch is padded to the largest
  (train.batches_by_size groups graphs of similar size for this reason). It runs among the tensors only: a graph can
  have many more indices than tensors.

## The readout
`pool` maps the rows of each graph to one vector: for each reduction in `READOUTS` (`mean`, `max`), the reduction of
h_t and of h_i, then log n_tensors and log n_indices; shape (B, 2 len(readout) H + 2). Mean and max do not depend on
the order of the rows [ZKR17]; the two size columns give back the size a mean forgets.

## The reference models
`to_homogeneous` turns the two kinds of nodes into one: the rows of h_t and h_i graph by graph, and the edges both
ways, i.e. the adjacency [[0, B], [B^T, 0]] of the incidence (Levi) graph [Lev42]. GIN and GPS of gnns.py read it.
