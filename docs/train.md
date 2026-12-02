# train: one run

`train(cfg)` trains one network of gnns.py on the components of an instances file and writes a run directory,
`results/runs/<name>/`. Script 05 is its command line.

## The data
The instances file needs the three files made from it by scripts 02 and 03: the components, the descriptors and the
features. `features.load_files` reads the four, `features.build_samples` makes one sample per component with its
split label, and:

1. `Scaler.fit` takes a transform per target from the TRAIN samples only: log1p for a "log" target (features.TARGETS),
   then the mean and standard deviation. A binary target is left as it is. `inverse` undoes it for reporting.
2. `to_graphs` turns each sample into a graph of PyTorch Geometric with two kinds of nodes, `tensor` and `index`, and
   one kind of edge, (`tensor`, `carries`, `index`); it keeps the columns the model's encodings ask for
   (features.columns).
3. `batches_by_size` sorts the graphs by node count and cuts them into batches of at most `max_nodes` nodes (a larger
   graph is a batch of its own). Graphs of similar size go together because the attention units pad every graph of a
   batch to the largest. The bound is on nodes, not on the padded cost B n_max^2.
4. `make_loader` glues the graphs of each batch into one disconnected graph.

A component above `features.RWPE_MAX_TENSORS` tensors has no random-walk encoding and is skipped (counted as
`too_large`); a val or test component equal to a train one is labelled `seen` and left out of both.

## The loss
The mean over the targets of: the Huber loss (delta 1) on the scaled value for linear and log targets, binary
cross-entropy on the logit for binary ones. A missing label (NaN) contributes nothing; a target with no label in a
batch is left out of that batch's mean. On the log scale the loss weighs relative errors.

## The loop
AdamW (lr 1e-3, weight decay 1e-2), a linear warm-up over the first epoch, then a cosine down to 0 at the last
epoch; gradients clipped at norm 1. The run goes through every epoch: there is no early stop. After each epoch the
loss on val is measured, and the weights of the epoch with the lowest val loss are kept in best.pt (the train loss
decides if there are no val samples). The seed fixes the weights and the order of the batches. The model runs on the
GPU if there is one.

## TrainConfig
| field | default | meaning |
|---|---|---|
| `name` | "run" | the name of the run directory |
| `model`, `spec` | "base", None | a gnns.MODELS name, or any spec (`spec` wins) |
| `targets` | None | the targets learnt; None is every target of features.TARGETS |
| `split`, `held_out` | "random", None | how features.split_labels cuts; the family or member left out by "family" |
| `seed` | 0 | |
| `epochs` | 100 | the cosine runs over all of them |
| `lr`, `weight_decay`, `warmup_epochs` | 1e-3, 1e-2, 1.0 | |
| `max_nodes` | 20000 | the nodes per batch |
| `suite` | results/instances/classifier.jsonl | the instances file |

Script 05 sets the split to "size" by default (train and val up to `features.SIZE_SPLIT_MAX_N` tensors, test
above), the model to `gin`, and names the run `<model>_<split>[_<held-out>]_s<seed>`.

## The run directory
- `config.json`: the config, with the resolved spec (so a run is rebuilt without MODELS), the sample counts (train,
  val, test, seen, too_large), the number of parameters and the library versions.
- `metrics.csv`: per epoch the train loss, the val loss, the best epoch so far, the learning rate and the seconds.
- `best.pt`: the weights, the scaler, the config, the targets and the epoch of the best val loss.

With `verbose` (script 05) it prints the sample counts, the parameter count and one line per epoch.
