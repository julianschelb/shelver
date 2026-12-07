"""Tests of the trained baselines: the research rules for epochs and patience, the conditional
outputs, and (slow) training with a tiny random BERT."""

import pytest

import shelver
from shelver import ConditionalBert, FlatBert, Hydra
from shelver.methods.encoder import research_epochs, research_patience

TINY = "hf-internal-testing/tiny-random-bert"


def test_research_epochs_and_patience():
    # hmc/queue.py: 500 documents get 64 epochs with patience 16; 50,000 documents 10 with patience 3
    assert research_epochs(500) == 64 and research_patience(500, 64) == 16
    assert research_epochs(2000) == 20 and research_patience(2000, 20) == 5
    assert research_epochs(50_000) == 10 and research_patience(50_000, 10) == 3
    assert research_epochs(30_000) == 14


def test_conditional_outputs_are_consistent(data):
    torch = pytest.importorskip("torch")
    model = ConditionalBert(data.taxonomy, device="cpu")
    model.nodes = list(data.taxonomy.nodes)
    logits = torch.randn(4, len(model.nodes))
    for output in ("sigmoid", "softmax"):
        model.output = output
        scores = model._node_scores(logits)
        parent = model._index()["parent"]
        for i, p in enumerate(parent.tolist()):
            if p >= 0:
                assert bool((scores[:, i] <= scores[:, p] + 1e-6).all())
    model.output = "softmax"
    top = model._node_scores(logits)[:, [model.nodes.index(n) for n in data.taxonomy.top_level]]
    assert torch.allclose(top.sum(dim=1), torch.ones(4))


def test_conditional_sigmoid_mask(data):
    torch = pytest.importorskip("torch")
    model = ConditionalBert(data.taxonomy, device="cpu")
    model.nodes = list(data.taxonomy.nodes)
    model.output = "sigmoid"
    targets = torch.zeros(1, len(model.nodes))
    targets[0, model.nodes.index("S")] = 1
    big = torch.zeros(1, len(model.nodes))
    big[0, model.nodes.index("AMJ")] = 50.0  # a node under a non-gold parent: masked out
    assert float(model._loss(big, targets)) == pytest.approx(
        float(model._loss(torch.zeros_like(big), targets))
    )


@pytest.mark.slow
@pytest.mark.parametrize("cls", [FlatBert, ConditionalBert, Hydra])
def test_training_saving_loading(cls, data, tmp_path):
    model = cls(data.taxonomy, encoder=TINY, epochs=2, batch_size=4, device="cpu", progress=False)
    model.fit(data.train, dev=data.dev)
    assert model.trained_on == 14 and 1 <= len(model.history) <= 2 and "dev_hf1" in model.history[0]
    before = model.predict_scores(data.test)
    model.save(tmp_path / "m")
    loaded = shelver.load(tmp_path / "m", device="cpu", progress=False)
    after = loaded.predict_scores(data.test)
    for a, b in zip(before, after):
        assert set(a) == set(b) and all(abs(a[n] - b[n]) < 1e-5 for n in a)
    if cls is not FlatBert:
        assert shelver.evaluate(loaded, data.test).inconsistency == 0.0 or cls is Hydra
    loaded.taxonomy.add_node("SPC", parent="SP")
    with pytest.warns(shelver.ShelverWarning, match="added after training"):
        loaded.predict(["x"])
