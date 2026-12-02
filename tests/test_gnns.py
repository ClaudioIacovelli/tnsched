"""gnns.py and the units of layers.py: a forward pass for every half-step, update and mixer, the readout's invariances
(the order of the rows of a graph, the graphs batched with it), and the spec's JSON round trip."""
import json

import pytest

torch = pytest.importorskip("torch")                  # the model side: a data-only install skips this file
pytest.importorskip("torch_geometric")
from conftest import TEST_TARGETS, batch_of, graphs_of, mini_files
from torch_geometric.data import Batch

from tnsched import gnns, train
from tnsched.layers import LayerSpec, to_homogeneous, pool, scatter_softmax, to_padded

UNITS = [LayerSpec(), LayerSpec(half_step="attn"), LayerSpec(half_step="sheaf", sheaf_dim=4),
         LayerSpec(update="antisym"), LayerSpec(mixer="vn"), LayerSpec(mixer="attn"), LayerSpec(mixer="lowrank")]


def small(layer: LayerSpec, encodings=("rwpe",)) -> gnns.GnnSpec:
    return gnns.GnnSpec(hidden=16, layers=(layer,) * 2, encodings=encodings)


# Batch norm (GIN, GPS) couples the graphs of a batch in training: the batch-independence and permutation tests run
# every network in eval mode, where its running statistics are fixed (and dropout is off).
SMALL_GIN = gnns.GinSpec(hidden=16, layers=3, encodings=("rwpe",))
SMALL_GPS = gnns.GpsSpec(hidden=16, layers=2, heads=4, pe_dim=4)
MODEL_CLASSES = ([small(layer) for layer in UNITS]
                 + [SMALL_GIN, SMALL_GPS, gnns.GpsSpec(hidden=16, layers=2, encodings=())])


def three_families() -> list:
    """The graphs of a few small components of three families."""
    return graphs_of(mini_files(("randreg", "hyper", "tree"), (0, 1)))


def outputs(net: torch.nn.Module, graphs: list) -> torch.Tensor:
    with torch.no_grad():
        return net(Batch.from_data_list(graphs))                                                # (B, K)


@pytest.mark.parametrize("layer", UNITS)
@pytest.mark.parametrize("encodings", [("rwpe",), ()])
def test_a_forward_pass_on_a_batch_of_four_components_gives_b_by_k_and_a_finite_loss(layer, encodings):
    batch = batch_of(mini_files(("randreg", "hyper"), (0, 1)), 4, encodings)
    out = gnns.GNN(small(layer, encodings), TEST_TARGETS)(batch)
    assert out.shape == (4, len(TEST_TARGETS)) and torch.isfinite(out).all()
    assert torch.isfinite(train.loss(out, batch.y, train.Scaler.fit(TEST_TARGETS, batch.y)))


@pytest.mark.parametrize("spec", MODEL_CLASSES)
def test_the_output_of_a_graph_does_not_depend_on_the_graphs_batched_with_it(spec):
    """No edge joins two graphs and every pool and mixer is per graph, so a graph gives the same output alone, in a
    batch of two, or in a batch of four in another order."""
    torch.manual_seed(0)
    data = three_families()
    net = gnns.build(spec, TEST_TARGETS).eval()
    alone = torch.cat([outputs(net, [d]) for d in data[:4]])
    assert torch.allclose(outputs(net, data[:4]), alone, atol=1e-5)
    assert torch.allclose(outputs(net, data[:2]), alone[:2], atol=1e-5)
    assert torch.allclose(outputs(net, [data[3], data[1], data[0], data[2]]), alone[[3, 1, 0, 2]], atol=1e-5)


@pytest.mark.parametrize("spec", MODEL_CLASSES)
def test_renumbering_the_tensor_rows_and_the_index_rows_of_one_graph_changes_nothing(spec):
    """The same graph with its rows in another order (the edges renumbered with them): every unit and every pool is
    invariant under a permutation of the rows, so the output of the graph is the same."""
    torch.manual_seed(0)
    data = three_families()
    d = data[0]
    T, I = d["tensor"].num_nodes, d["index"].num_nodes
    perm_t, perm_i = torch.randperm(T), torch.randperm(I)                  # new row j is old row perm[j]
    new_t, new_i = torch.argsort(perm_t), torch.argsort(perm_i)            # old row r is new row new[r]
    edge = d["tensor", "carries", "index"].edge_index
    moved = d.clone()
    moved["tensor"].x, moved["index"].x = d["tensor"].x[perm_t], d["index"].x[perm_i]
    moved["tensor", "carries", "index"].edge_index = torch.stack([new_t[edge[0]], new_i[edge[1]]])
    net = gnns.build(spec, TEST_TARGETS).eval()
    assert torch.allclose(outputs(net, [moved, data[1]]), outputs(net, [d, data[1]]), atol=1e-5)


def test_the_readout_pools_tensors_and_indices_and_counts_both():
    """pool gives, per graph, mean and max of the tensor rows, mean and max of the index rows, log n_t and log n_i."""
    h_t = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.0], [0.0, 4.0]])          # (T, H) = (5, 2)
    h_i = torch.tensor([[1.0, 2.0], [3.0, 0.0], [2.0, 1.0], [5.0, 5.0]])                       # (I, H) = (4, 2)
    graph_t, graph_i = torch.tensor([0, 0, 0, 1, 1]), torch.tensor([0, 0, 0, 1])
    out = pool(h_t, h_i, graph_t, graph_i, 2, ("mean", "max"))
    log = torch.log(torch.tensor([3.0, 2.0, 3.0, 1.0]))
    expect = torch.tensor([[2 / 3, 2 / 3, 2, 1, 1, 1, 3, 2, log[0], log[2]],
                           [1, 2, 5, 5, 2, 4, 5, 5, log[1], log[3]]])
    assert out.shape == (2, 2 * 2 * 2 + 2) and torch.allclose(out, expect)


def test_to_padded_places_the_rows_of_each_graph_side_by_side_keeping_their_order():
    h = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]])                                     # (n, H) = (5, 1)
    graph = torch.tensor([0, 0, 1, 1, 1])                                                      # rows graph by graph
    padded, pad, pos = to_padded(h, graph, 2)
    assert torch.equal(padded[..., 0], torch.tensor([[1.0, 2.0, 0.0], [3.0, 4.0, 5.0]]))
    assert torch.equal(pad, torch.tensor([[False, False, True], [False, False, False]]))
    assert torch.equal(padded[graph, pos], h)


def test_scatter_softmax_sums_to_one_over_each_group_column_by_column():
    score = torch.tensor([[0.0, 1.0], [2.0, 3.0], [1.0, 1.0], [5.0, -1.0]])                    # (E, m) = (4, 2)
    group = torch.tensor([1, 0, 1, 1])
    weights = scatter_softmax(score, group, 2)
    totals = torch.zeros(2, 2).index_add_(0, group, weights)                                  # (n_groups, m)
    assert torch.allclose(totals, torch.ones(2, 2)) and torch.equal(weights[1], torch.ones(2))
    assert torch.allclose(weights[[0, 2, 3], 0], torch.softmax(score[[0, 2, 3], 0], 0))


def test_the_spec_survives_a_json_round_trip_and_a_shared_layer_must_be_one_kind():
    spec = gnns.GnnSpec(hidden=32, layers=(LayerSpec(half_step="sheaf", sheaf_dim=4), LayerSpec(mixer="vn")),
                          encodings=(), readout=("max",))
    assert gnns.spec_from_json(json.loads(json.dumps(spec.to_json()))) == spec
    assert gnns.model_spec("base") == gnns.GnnSpec()
    with pytest.raises(ValueError, match="share_weights"):
        gnns.GnnSpec(layers=(LayerSpec(), LayerSpec(mixer="vn")), share_weights=True)
    with pytest.raises(ValueError, match="unknown model"):
        gnns.model_spec("nope")
    shared = gnns.GNN(gnns.GnnSpec(hidden=16, layers=(LayerSpec(),) * 3, share_weights=True), TEST_TARGETS)
    assert len(shared.layers) == 1


def test_the_low_rank_mixer_has_m_probes_and_the_loss_reaches_them_and_both_kind_vectors():
    batch = batch_of(mini_files(("randreg", "hyper"), (0, 1)), 4)
    net = gnns.GNN(small(LayerSpec(mixer="lowrank", rank=3)), TEST_TARGETS)
    mixer = net.layers[0].mixer
    assert mixer.probes.shape == (3, 16)
    train.loss(net(batch), batch.y, train.Scaler.fit(TEST_TARGETS, batch.y)).backward()
    for p in (mixer.probes, mixer.kind_tensor, mixer.kind_index):
        assert p.grad is not None and p.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="rank >= 1"):
        LayerSpec(mixer="lowrank", rank=0)


def test_gin_gives_b_by_k_its_loss_reaches_eps_and_every_depth_and_its_spec_survives_json():
    batch = batch_of(mini_files(("randreg", "hyper"), (0, 1)), 4)
    net = gnns.build(SMALL_GIN, TEST_TARGETS)
    out = net(batch)
    assert isinstance(net, gnns.GIN) and out.shape == (4, len(TEST_TARGETS)) and torch.isfinite(out).all()
    train.loss(out, batch.y, train.Scaler.fit(TEST_TARGETS, batch.y)).backward()
    assert len(net.predict) == SMALL_GIN.layers + 1
    for p in [layer.eps for layer in net.layers] + [w.weight for w in net.predict]:
        assert p.grad is not None and p.grad.abs().sum() > 0
    for spec in (SMALL_GIN, SMALL_GPS, small(LayerSpec(mixer="vn"))):
        assert gnns.spec_from_json(json.loads(json.dumps(spec.to_json()))) == spec
    with pytest.raises(ValueError, match="unknown architecture"):
        gnns.spec_from_json({"hidden": 16})
    with pytest.raises(ValueError, match="msg_dim must equal hidden"):
        gnns.GNN(small(LayerSpec(half_step="attn", update="gin")), TEST_TARGETS)


def test_to_homogeneous_gives_the_rows_graph_by_graph_tensors_first_and_every_incidence_both_ways():
    h_t, h_i = torch.zeros(2, 1), torch.ones(3, 1)                                            # T = 2, I = 3
    edge = torch.tensor([[0, 0, 1], [0, 2, 1]])                                                # (2, E) tensor, index
    h, one_edge, graph = to_homogeneous(h_t, h_i, edge, torch.tensor([0, 1]), torch.tensor([0, 0, 1]))
    # graph 0: tensor 0, indices 0 and 1; graph 1: tensor 1, index 2
    assert torch.equal(h[:, 0], torch.tensor([0.0, 1, 1, 0, 1])) and torch.equal(graph, torch.tensor([0, 0, 0, 1, 1]))
    assert torch.equal(one_edge, torch.tensor([[0, 0, 3, 1, 4, 2], [1, 4, 2, 0, 0, 3]]))


def test_gps_gives_b_by_k_and_its_loss_reaches_the_attention_the_local_gin_and_the_encoding():
    batch = batch_of(mini_files(("randreg", "hyper"), (0, 1)), 4)
    net = gnns.build(SMALL_GPS, TEST_TARGETS)
    out = net(batch)
    assert isinstance(net, gnns.GPS) and out.shape == (4, len(TEST_TARGETS)) and torch.isfinite(out).all()
    train.loss(out, batch.y, train.Scaler.fit(TEST_TARGETS, batch.y)).backward()
    layer = net.layers[0]
    for p in (layer.attn.in_proj_weight, layer.conv.nn[0].weight, net.embed_tensor.pe.weight,
              net.embed_index.pe.weight):
        assert p.grad is not None and p.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="heads dividing hidden"):
        gnns.GpsSpec(hidden=18, heads=4)


@pytest.mark.parametrize("name", list(gnns.MODELS))
def test_every_row_of_models_builds_and_runs_forward_and_backward(name):
    batch = batch_of(mini_files(("randreg", "hyper"), (0, 1)), 4, gnns.model_spec(name).encodings)
    net = gnns.build(gnns.model_spec(name), TEST_TARGETS)
    out = net(batch)
    assert out.shape == (4, len(TEST_TARGETS)) and torch.isfinite(out).all()
    train.loss(out, batch.y, train.Scaler.fit(TEST_TARGETS, batch.y)).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())
