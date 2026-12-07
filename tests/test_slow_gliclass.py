"""CPU smoke tests with the real GLiClass edge model (32M parameters) and a tiny random encoder.

Run with ``pytest -m slow``; the models are downloaded from the Hugging Face Hub on first use.
"""

import pytest

import shelver
from shelver import HierarchicalGLiClass, ZeroShotGLiClass

pytestmark = pytest.mark.slow

TINY_ENCODER = {"embedder": "hf-internal-testing/tiny-random-bert", "embedder_revision": None}


def test_zero_shot_gliclass_edge(data):
    zs = ZeroShotGLiClass(data.taxonomy, preset="edge", device="cpu", progress=False).fit(
        dev=data.dev
    )
    report = shelver.evaluate(zs, data.test, train=data.train)
    assert 0 <= report.hf1 <= 1 and zs.settings["passes_per_doc"] > 0


def test_hierarchical_gliclass_edge_trains_saves_and_loads(data, tmp_path):
    import torch

    model = HierarchicalGLiClass(
        data.taxonomy, preset="paper", model="edge", epochs=1, device="cpu", progress=False
    )
    state = torch.get_rng_state()
    model.fit(data.train, dev=data.dev)
    assert torch.equal(state, torch.get_rng_state())  # the caller's random state is kept
    assert model.trained_on == 14 and len(model.history) == 1 and model.history[0]["train_loss"] > 0
    before = model.predict_scores(data.test)
    model.save(tmp_path / "m")
    assert (tmp_path / "m" / "model").exists()
    loaded = shelver.load(tmp_path / "m", device="cpu", progress=False)
    loaded.save(tmp_path / "again")  # the weights are copied without loading them
    assert loaded._scorer is None and (tmp_path / "again" / "model").exists()
    after = loaded.predict_scores(data.test)
    for a, b in zip(before, after):
        assert set(a) == set(b) and all(abs(a[n] - b[n]) < 1e-5 for n in a)


def test_relevance_children_with_an_encoder(data):
    model = HierarchicalGLiClass(
        data.taxonomy,
        preset="relevance-2-bottom-up",
        model="edge",
        epochs=1,
        device="cpu",
        progress=False,
        **TINY_ENCODER,
    )
    model.fit(data.train, dev=data.dev)
    assert model.settings["bottom_up"] in (0.6, 0.8, 1.0)
    data.taxonomy.add_node("SPC", parent="SP", name="Cosmology")
    assert "SPC" in model.predict_scores(["The early universe and its expansion."], top=50)[0]


def test_embedding_similarity_with_a_tiny_encoder(data):
    model = shelver.EmbeddingSimilarity(
        data.taxonomy, model=TINY_ENCODER["embedder"], revision=None, device="cpu", progress=False
    ).fit(dev=data.dev)
    assert len(model.predict(data.test)) == 8
