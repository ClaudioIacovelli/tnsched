"""train.py on the path of features.py: the graphs of PyTorch Geometric and their batches, the scaler, the loss and a
short run."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")                  # the model side: a data-only install skips this file
pytest.importorskip("torch_geometric")
from conftest import TEST_TARGETS, gen, graphs_of, mini_files, samples_of
from torch_geometric.data import Batch

from tnsched import descriptors, features, gnns, train
from tnsched.features import component_input
from tnsched.layers import LayerSpec
from tnsched.train import Scaler

F_T, F_I, K = len(features.NATIVE_FEATURES["tensor"]), len(features.NATIVE_FEATURES["index"]), len(features.RWPE_STEPS)


# --- the graphs and their batches ---------------------------------------------------------------

def test_to_data_keeps_the_columns_of_the_asked_encodings_and_a_plain_spec_only_the_native_ones():
    samples = samples_of(mini_files(("randreg",), (0, 1)))
    full, plain = train.to_graphs(samples.inputs, samples.y, ("rwpe",)), train.to_graphs(samples.inputs, samples.y, ())
    both = train.to_graphs(samples.inputs, samples.y, ("rwpe", "balls"))
    x = samples.inputs[0]
    assert torch.equal(both[0]["tensor"].x, torch.from_numpy(x.x_tensor)) and full[0].y.shape == (1, len(TEST_TARGETS))
    assert full[0]["tensor"].x.shape[1] == F_T + K
    assert torch.equal(full[0]["tensor"].x, both[0]["tensor"].x[:, :F_T + K])
    assert plain[0]["tensor"].x.shape == (len(x.x_tensor), F_T) and plain[0]["index"].x.shape[1] == F_I
    assert torch.equal(plain[0]["tensor"].x, full[0]["tensor"].x[:, :F_T])
    assert full[0].num_nodes == len(x.x_tensor) + len(x.x_index)


def test_a_batch_glues_the_rows_shifts_the_edges_and_says_which_graph_each_tensor_row_is_of():
    """The rows of the graphs are concatenated; edge_index is shifted by the rows of the graphs before it, so no edge
    joins two graphs; batch["tensor"].batch is the graph of each tensor row; y becomes (B, K)."""
    a, b = [component_input(descriptors.split(gen(f, n, s).core, 0)[0])
            for f, n, s in (("randreg", 32, 0), ("hyper", 16, 1))]
    y = np.tile(np.arange(3, dtype=np.float32), (2, 1))                                                  # (2, 3)
    batch = Batch.from_data_list(train.to_graphs([a, b], y, ("rwpe",)))
    edge = batch["tensor", "carries", "index"].edge_index
    Ta, Ia, Tb, Ib = len(a.x_tensor), len(a.x_index), len(b.x_tensor), len(b.x_index)
    assert batch.num_graphs == 2 and batch.y.shape == (2, 3) and batch["tensor"].x.shape == (Ta + Tb, F_T + K)
    assert batch["index"].x.shape == (Ia + Ib, F_I + K) and batch["tensor"].batch.tolist() == [0] * Ta + [1] * Tb
    assert batch["index"].batch.tolist() == [0] * Ia + [1] * Ib
    ea = a.edge.shape[1]
    assert torch.equal(edge[:, :ea], torch.from_numpy(a.edge))
    assert torch.equal(edge[:, ea:], torch.from_numpy(b.edge) + torch.tensor([[Ta], [Ia]]))
    # no edge joins two graphs
    assert edge[0, :ea].max() < Ta <= edge[0, ea:].min()
    assert edge[1, :ea].max() < Ia <= edge[1, ea:].min()


def test_size_batches_sorts_the_graphs_by_size_fills_a_batch_up_to_max_nodes_and_a_larger_graph_is_alone():
    data = graphs_of(mini_files(("randreg", "tree"), range(3)))
    sizes = [d.num_nodes for d in data]
    cap = 2 * max(sizes) + 1
    batches = train.batches_by_size(data, cap)
    flat = [i for b in batches for i in b]
    # every graph once, by size
    assert sorted(flat) == list(range(len(data))) and [sizes[i] for i in flat] == sorted(sizes)
    assert all(sum(sizes[i] for i in b) <= cap for b in batches)
    # cut only when full
    assert all(sum(sizes[i] for i in b) + sizes[c[0]] > cap for b, c in zip(batches, batches[1:]))
    # nothing fits: one each
    assert train.batches_by_size(data, min(sizes) - 1) == [[i] for i in flat]


def test_make_loader_gives_the_batches_in_the_order_asked_with_one_label_row_per_graph():
    data = graphs_of(mini_files(("randreg", "tree"), range(3)))
    batches = train.batches_by_size(data, 2 * max(d.num_nodes for d in data) + 1)
    order = list(range(len(batches)))[::-1]
    loaded = list(train.make_loader(data, batches, order))
    assert [b.num_graphs for b in loaded] == [len(batches[j]) for j in order]
    for b, j in zip(loaded, order):
        assert torch.allclose(b.y, torch.cat([data[i].y for i in batches[j]]), equal_nan=True)   # NaN: no label


def test_the_schedule_warms_up_then_falls_to_zero_and_stays_there_past_the_last_step():
    assert train._lr_factor(0, 10, 100) == pytest.approx(0.1) and train._lr_factor(9, 10, 100) == pytest.approx(1.0)
    assert train._lr_factor(100, 10, 100) == pytest.approx(0.0, abs=1e-12)
    assert train._lr_factor(150, 10, 100) == pytest.approx(0.0, abs=1e-12)


# --- the scaler ---------------------------------------------------------------------------------------


def test_the_scaler_is_fitted_on_the_labels_that_exist_and_inverts():
    targets = ("tw_lower", "planar", "ball_dimension")
    y = torch.tensor([[1.0, 1.0, 0.4], [10.0, 0.0, float("nan")], [100.0, 1.0, 0.6], [float("nan"), 0.0, 0.5]])
    s = Scaler.fit(targets, y)
    z = torch.log1p(torch.tensor([1.0, 10.0, 100.0]))
    assert s.mean[0].item() == pytest.approx(z.mean().item())
    assert s.std[0].item() == pytest.approx(z.std(unbiased=False).item())
    # a binary target is left alone
    assert s.mean[1].item() == 0.0 and s.std[1].item() == 1.0
    assert s.mean[2].item() == pytest.approx(0.5) and bool(s.log.tolist() == [True, False, False])    # linear: identity
    t = s.transform(y)
    assert torch.isnan(t[1, 2]) and torch.equal(t[:, 1], y[:, 1])
    back = s.inverse(t)
    assert torch.allclose(back[~torch.isnan(y)], y[~torch.isnan(y)], atol=1e-4)
    again = Scaler.from_json(s.to_json())
    assert again.targets == s.targets and torch.allclose(again.mean, s.mean) and torch.allclose(again.std, s.std)
    # a target with no label: 0 and 1
    empty = Scaler.fit(("tw_lower",), torch.full((3, 1), float("nan")))
    assert empty.mean.tolist() == [0.0] and empty.std.tolist() == [1.0]


# --- the model and the loss ----------------------------------------------------------------------

def test_the_scaler_refuses_a_negative_label_of_a_log_target_and_names_it():
    with pytest.raises(ValueError, match="tw_lower"):
        Scaler.fit(("planar", "tw_lower"), torch.tensor([[0.0, 2.0], [1.0, -1.0]]))


def test_the_loss_ignores_missing_labels_and_is_zero_with_none():
    out = torch.zeros(2, 2, requires_grad=True)                                     # (B, K): tw_lower, planar
    s = Scaler.fit(("tw_lower", "planar"), torch.tensor([[1.0, 1.0], [3.0, 0.0]]))
    nan = float("nan")
    assert train.loss(out, torch.tensor([[1.0, nan], [nan, nan]]), s).item() > 0
    none = train.loss(out, torch.full((2, 2), nan), s)
    assert none.item() == 0.0 and none.requires_grad


# --- a run ---------------------------------------------------------------------------------

def test_the_run_goes_through_every_epoch_and_keeps_the_best_by_val(tmp_path):
    spec = gnns.GnnSpec(hidden=8, layers=(LayerSpec(),))
    cfg = train.TrainConfig(name="t", spec=spec, targets=TEST_TARGETS, epochs=3, lr=0.0, max_nodes=400)
    run = train.train(cfg, mini_files(), run_root=tmp_path)                       # lr 0: the val loss never improves
    lines = (run / "metrics.csv").read_text().splitlines()
    assert len(lines) == 4 and lines[-1].split(",")[3] == "1"                     # no stop: epochs 1-3; the best is 1


def test_two_epochs_write_a_run_and_the_samples_carry_one_label_each_with_seen_for_a_copy_of_train(tmp_path):
    files = mini_files()
    spec = gnns.GnnSpec(hidden=16, layers=(LayerSpec(),) * 2)
    cfg = train.TrainConfig(name="t", spec=spec, targets=TEST_TARGETS, epochs=2, max_nodes=400)
    run = train.train(cfg, files, run_root=tmp_path)
    lines = (run / "metrics.csv").read_text().splitlines()
    assert (run / "best.pt").exists() and len(lines) == 3 and "best_epoch" in lines[0]
    ckpt = torch.load(run / "best.pt", weights_only=False)
    assert ckpt["scaler"]["targets"] == list(TEST_TARGETS) and ckpt["targets"] == list(TEST_TARGETS)
    saved = json.loads((run / "config.json").read_text(encoding="utf-8"))
    counts = saved["samples"]
    assert set(counts) == {"train", "val", "test", "seen", "too_large"}
    assert counts["train"] > 0 and saved["parameters"] > 0

    records = files[0]
    samples = samples_of(files)
    n = len(samples.inputs)
    assert n == len(records) and samples.y.shape == (n, len(TEST_TARGETS)) and samples.records == records
    assert sorted(sum((samples.indices(label) for label in ("train", "val", "test", "seen")), [])) == list(range(n))
    train_ids = {samples.inputs[i].id for i in samples.indices("train")}
    assert all(samples.inputs[i].id in train_ids for i in samples.indices("seen"))
    assert not any(samples.inputs[i].id in train_ids for i in samples.indices("val") + samples.indices("test"))
