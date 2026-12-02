# gnns: the networks

Every network maps a batch of components (train.make_loader) to one row of K numbers per component, one column per
target: a logit for a binary target, a scaled number otherwise (train.Scaler). `build(spec, targets)` makes the
network of a spec; the type of the spec picks the class.

## The incidence GNN
`GnnSpec` lists the units of layers.py, one `LayerSpec` per depth:

    tensor rows (T, F_t + k), index rows (I, F_i + k)
      -> one Linear per kind                     h_t (T, H), h_i (I, H), g = 0 (B, H)
      -> the Layers, one per LayerSpec           h_t (T, H), h_i (I, H), g (B, H)
      -> pool                                    (B, 2 len(readout) H + 2)
      -> one head mlp per target                 (B, K)

| field | default | meaning |
|---|---|---|
| `hidden` | 64 | H, the width of every node state |
| `layers` | 6 x `LayerSpec()` | one per depth: half-step `sum`, update `mlp`, mixer `none` |
| `share_weights` | False | one Layer applied at every depth (every entry must then be equal) |
| `encodings` | ("rwpe",) | the encodings of features.ENCODINGS the model reads after the native columns |
| `readout` | ("mean", "max") | the pools over the rows of each graph |

One head per target is multitask learning with a shared trunk [Car97]: the targets share every layer up to the pool.

## The two references
They use PyTorch Geometric's layers (`GINConv`, `GPSConv`) on the incidence graph read as one graph
(layers.to_homogeneous); each kind keeps its own input Linear, which tells the two kinds of nodes apart.

- `GinSpec`, GIN [XHLJ19]: 12 GIN layers (two per tensor hop, so it sees as far as the 6 Layers of `GnnSpec`), H = 64;
  the readout sums the rows at every depth, one Linear per depth, with dropout 0.5, as in the paper's code. No encoding,
  as published.
- `GpsSpec`, GPS [RGD22]: the values of its ZINC configuration with the random-walk encoding: 10 layers, H = 64, 4 heads,
  attention dropout 0.5, the encoding mapped to 28 of the 64 columns. Each layer adds a GIN branch and an attention
  branch over all the rows of a graph, tensors and indices together; the head is Linear ReLU Linear ReLU Linear
  (H -> H/2 -> H/4 -> K) on the summed rows.

The attention of GPS pads every graph of a batch to the largest one, so a batch costs B n_max^2 in memory. Without
gradients (validation) PyTorch's fused attention path took about ten times the memory of the training path on a
large graph, so gnns turns it off: validation runs the same computation as training.

## The comparison set
`MODELS` names the specs that script 05 uses (`--model NAME`):

| name | spec |
|---|---|
| `gin` | GIN as published, no encoding |
| `gin_rwpe` | GIN with the random-walk encoding [DLL22] |
| `gps` | GPS as published (its RWSE is rwpe) |
| `base` | the incidence GNN with its defaults |
| `vn` | base with a virtual-node mixer in every Layer |
| `lowrank` | base with the rank-4 mixer in every Layer |
| `balls` | base with the ball-size encoding too |
| `ours` | the rank-4 mixer and both encodings |
| `plain`, `allset_attn`, `sheaf2`, `adgn` | ablations: no encoding; attention half-steps; sheaf half-steps (d = 2); antisymmetric updates |

The rows are not matched in size; script 05 prints the number of parameters of each run, and `count_parameters`
gives it.

## Saving a spec
`spec.to_json()` gives a dict with an `"architecture"` key (`gnn`, `gin`, `gps`) and the fields; `spec_from_json`
reads any of them back, turning JSON lists into tuples and the layers of a `GnnSpec` into `LayerSpec`s. A run stores
its spec this way in config.json, so a run can be rebuilt without `MODELS`. `tensor_hops(spec)` is the number of
tensor hops a model sees: one per Layer, or half the layers of GIN and GPS.
