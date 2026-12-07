"""Tests of the hierarchical GLiClass with a fake decision model: label texts, chunks, items, the
walk, replay, decoders, extensions, tuning, presets, new nodes and persistence."""

import random

import pytest

import shelver
from fakes import FakeEncoder, FakeScorer
from shelver import HGLiClassConfig, HierarchicalGLiClass, ZeroShotGLiClass
from shelver.errors import ConfigError, ShelverError
from shelver.methods.hierarchical_gliclass import decoding, items, label_texts, losses, tuning, walk
from shelver.methods.hierarchical_gliclass.tree import ChunkTree
from shelver.taxonomy import ROOT


def model(data, **kwargs):
    kwargs.setdefault("preset", "paper")
    return HierarchicalGLiClass(
        data.taxonomy, scorer=FakeScorer(), encoder=FakeEncoder(), progress=False, **kwargs
    )


class TestLabelTexts:
    def test_static_lists_children_in_id_order(self, taxonomy):
        labels = label_texts.LabelTexts(taxonomy, "static", depth=1, words=20)
        assert labels.static["SM"] == "Science > Mathematics (Geometry; Number theory)"
        assert labels.static["SMN"] == "Science > Mathematics > Number theory"

    def test_depth_two_and_word_budget(self, taxonomy):
        labels = label_texts.LabelTexts(taxonomy, "static", depth=2, words=4)
        assert labels.static["S"] == "Science (Biology; Mathematics; Physics; Genetics;)"

    def test_none(self, taxonomy):
        assert label_texts.LabelTexts(taxonomy, "none").static["S"] == "Science"

    def test_relevance_orders_by_similarity(self, taxonomy):
        labels = label_texts.LabelTexts(taxonomy, "relevance", depth=1, words=20)
        enc = FakeEncoder()
        labels.set_node_vectors(
            taxonomy.nodes, enc.encode([taxonomy.path_text(n) for n in taxonomy.nodes])
        )
        view = labels.for_documents(["d"], enc.encode(["number theory and primes"]))
        assert view.text("d", "SM") == "Science > Mathematics (Number theory; Geometry)"
        assert view.top_nodes("d", 1, min_level=3) == ["SMN"]
        assert labels.sims == {}  # the view leaves the label texts unchanged

    def test_random_is_fixed_per_walk(self, taxonomy):
        labels = label_texts.LabelTexts(taxonomy, "random", depth=2, words=40)
        assert labels.text("d", "S", walk=1) == labels.text("d", "S", walk=1)
        texts = {labels.text("d", "S", walk=w) for w in range(6)}
        assert len(texts) > 1
        assert labels.text("d", "SMN") == "Science > Mathematics > Number theory"


class TestTreeItemsLosses:
    def test_chunks_balance_and_respect_the_budget(self, taxonomy):
        labels = label_texts.LabelTexts(taxonomy, "static")
        tree = ChunkTree(
            taxonomy, labels, lambda t: len(t.split()), label_budget=1000, chunk_size=2
        )
        assert tree.chunks[ROOT] == [["S", "A"]]
        assert tree.chunks["S"] == [
            ["SM", "SP"],
            ["SB"],
        ]  # round(1.5) == 2, as in the research code
        small = ChunkTree(taxonomy, labels, lambda t: 10, label_budget=15, chunk_size=32)
        assert all(len(p) == 1 for p in small.chunks["S"])

    def test_items(self, data):
        labels = label_texts.LabelTexts(data.taxonomy, "static")
        tree = ChunkTree(data.taxonomy, labels, lambda t: 1, 1000)
        gold = [frozenset({"S", "SM", "SMN"})]
        out = items.build_items(gold, tree, 2, random.Random(1))
        nodes = [tuple(chunk) for _, chunk, _, _ in out]
        assert nodes[:3] == [("S", "A"), ("SM", "SP", "SB"), ("SMN", "SMG")]
        assert out[0][3] == [1.0, 0.0] and len(out) == 5  # root, S, SM, and two wrong branches

    def test_prior_logits(self, taxonomy):
        prior = losses.prior_logits(taxonomy.parent_map(), [frozenset({"S", "SM"})] * 3)
        assert prior["S"] > prior["A"] and prior["SM"] > prior["SP"]

    def test_losses(self):
        torch = pytest.importorskip("torch")
        logits = torch.tensor([[2.0, -1.0, 0.0]])
        targets = torch.tensor([[1.0, 0.0, 0.0]])
        mask = torch.tensor([[1.0, 1.0, 0.0]])
        assert float(losses.bce(logits, targets, mask)) == pytest.approx(0.2201, abs=1e-3)
        assert float(losses.bce_with_rank(1.0)(logits, targets, mask)) > float(
            losses.bce(logits, targets, mask)
        )


class TestWalkAndReplay:
    def tree(self, taxonomy):
        return ChunkTree(taxonomy)

    def test_replay_is_the_path_product(self, taxonomy):
        dec = {"S": 0.9, "A": 0.2, "SM": 0.8, "SP": 0.1, "SB": 0.05, "SMN": 0.5, "SMG": 0.4}
        out = walk.replay(self.tree(taxonomy), dec, t=0.05, k=5)
        assert out["SMN"] == pytest.approx(0.9 * 0.8 * 0.5) and "AM" not in out
        strict = walk.replay(self.tree(taxonomy), dec, t=0.3, k=1)
        assert set(strict) == {"S", "A", "SM", "SP", "SB", "SMN", "SMG"}
        assert set(walk.replay(self.tree(taxonomy), dec, t=0.95, k=5)) == {"S", "A"}

    def test_bottom_up_flow_lifts_a_parent(self, taxonomy):
        dec = {"S": 0.9, "A": 0.1, "AM": 0.2, "AL": 0.9, "ALP": 0.95, "ALN": 0.1}
        plain = walk.replay(self.tree(taxonomy), dec, t=0.05, k=5)
        flow = walk.replay(self.tree(taxonomy), dec, t=0.05, k=5, lam=1.0)
        assert flow["A"] == pytest.approx(0.95) and flow["ALP"] > plain["ALP"]

    def test_replay_of_the_loosest_walk_equals_the_strict_walk(self, data):
        m = model(data)
        scorer, tree, labels = m._structures()
        texts = data.dev.texts
        loose, _ = walk.decide(scorer, tree, labels, data.dev.ids, texts, 0.05, 5)
        strict, _ = walk.decide(scorer, tree, labels, data.dev.ids, texts, 0.3, 3)
        for lo, st in zip(loose, strict):
            assert walk.replay(tree, lo, 0.3, 3) == pytest.approx(walk.replay(tree, st, 0.3, 3))

    def test_decoders(self, taxonomy):
        tree = self.tree(taxonomy)
        dec = {"S": 0.9, "A": 0.8, "SM": 0.5, "SP": 0.45, "SB": 0.1}
        raised = decoding.relative(tree, dec, 0.05, 5, 0.0, rho=0.8)
        assert raised["SP"] == pytest.approx(0.9 * 0.5)
        expected = decoding.expected_hf1(tree, dec, 0.05, 5, 0.0, alpha=1.0)
        assert (
            min(v for v in expected.values() if v >= 0.5) >= 0.5 and max(expected.values()) <= 1.0
        )
        both = decoding.combine_direct(tree, walk.replay(tree, dec, 0.05, 5), {"SMN": 0.7}, 1.0)
        assert both["SMN"] == 0.7 and both["SM"] >= 0.7 and both["S"] >= 0.7
        assert decoding.average([{"a": 1.0}, {"a": 0.0, "b": 1.0}]) == {"a": 0.5, "b": 0.5}
        assert decoding.per_doc_norm([("a", 0.5), ("b", 0.25)]) == [("a", 1.0), ("b", 0.5)]

    def test_grid_orders(self):
        plain = list(tuning.setting_grid((0.1, 0.05), (5, 3), (0.0, 1.0)))
        assert [(s["bottom_up"], s["expand_threshold"], s["max_children"]) for s in plain[:3]] == [
            (0.0, 0.05, 3),
            (0.0, 0.05, 5),
            (0.0, 0.1, 3),
        ]
        inside = list(
            tuning.setting_grid((0.1,), (3,), (0.0, 1.0), ("rho", (0.5,)), bottom_up_innermost=True)
        )
        assert [s["bottom_up"] for s in inside] == [0.0, 1.0] and inside[0]["rho"] == 0.5


class TestModel:
    def test_zero_shot_tuning_and_prediction(self, data):
        m = model(data).fit(dev=data.dev)
        assert m.threshold_tuned and m.trained_on is None
        assert set(m.settings) >= {
            "expand_threshold",
            "max_children",
            "bottom_up",
            "per_doc_norm",
            "threshold",
            "dev_hf1",
        }
        preds = m.predict(["Black holes bend the light of distant stars, a question of physics."])
        assert preds[0].top(1)[0].node in {"S", "SP", "SPA"}

    def test_report(self, data):
        m = model(data).fit(dev=data.dev)
        report = shelver.evaluate(m, data.test, train=data.train)
        assert 0 < report.hf1 <= 1 and report.inconsistency == 0.0

    @pytest.mark.parametrize(
        "preset",
        [
            "paper-bottom-up",
            "relevance-1",
            "relevance-2-bottom-up",
            "relevance-2-direct",
            "relevance-2-entry-points",
            "random-walks",
        ],
    )
    def test_presets_tune(self, data, preset):
        m = model(data, preset=preset).fit(dev=data.dev)
        assert m.settings["dev_hf1"] > 0
        assert len(m.predict(data.test)) == 8

    @pytest.mark.parametrize("decoder", ["relative", "expected_hf1"])
    def test_decoders_tune(self, data, decoder):
        m = model(data, decoder=decoder, bottom_up=(0.0, 0.6)).fit(dev=data.dev)
        assert ("rho" if decoder == "relative" else "alpha") in m.settings

    def test_recommended_preset_is_the_default(self, data):
        m = HierarchicalGLiClass(data.taxonomy, scorer=FakeScorer(), encoder=FakeEncoder())
        assert (
            m.preset == "recommended"
            and m.config.label_children == "relevance"
            and m.config.label_depth == 2
        )
        same = shelver.recommended(data.taxonomy, scorer=FakeScorer())
        assert same.config == m.config and same.preset == m.preset

    @pytest.mark.parametrize("extra", [{"entry_points": 2}, {"direct": 6}])
    def test_retuning_with_a_view_that_needs_embeddings(self, data, extra):
        m = model(data, preset="paper").fit(dev=data.dev)
        m.tune(data.dev, **extra)
        assert m.threshold_tuned and m.predict(data.test)

    def test_failed_tuning_keeps_the_config(self, data):
        m = model(data).fit(dev=data.dev)
        before = (m.config, m.settings, m.threshold)
        with pytest.raises(shelver.UnknownNodeError):
            m.tune([{"id": "x", "text": "t", "labels": ["NOPE"]}], bottom_up=(0.6,))
        assert (m.config, m.settings, m.threshold) == before

    def test_tune_as_the_other_variant(self, data):
        m = model(data).fit(dev=data.dev)
        m.tune(data.dev, bottom_up=(0.6, 0.8, 1.0))
        assert m.settings["bottom_up"] in (0.6, 0.8, 1.0)
        with pytest.raises(ConfigError, match="cannot change after training"):
            m.tune(data.dev, lr=1e-3)

    def test_new_nodes_are_scored_without_retraining(self, data):
        m = model(data).fit(dev=data.dev)
        data.taxonomy.add_node("SPC", parent="SP", name="Cosmology")
        scores = m.predict_scores(["Cosmology and the physics of the early universe."], top=50)[0]
        assert "SPC" in scores

    def test_direct_walk_and_replay_agree(self, data):
        m = model(data).fit(dev=data.dev)
        setting = dict(m.settings)
        assert m._walks_directly(setting)
        direct = m.predict_scores(data.test)
        m._walks_directly = lambda s: False
        assert m.predict_scores(data.test) == direct

    def test_decisions(self, data):
        m = model(data)
        assert set(m.decisions(data.dev[:1])[0]) >= {"S", "A"}
        forced = m.decisions(data.dev[:1], teacher_forced=True)[0]
        assert set(forced) == {"S", "A", "SM", "SP", "SB", "SPQ", "SPA"}

    def test_save_and_load_without_training(self, data, tmp_path):
        m = model(data, preset="relevance-2").fit(dev=data.dev)
        m.save(tmp_path / "m")
        assert (
            not (tmp_path / "m" / "model").exists()
            and (tmp_path / "m" / "node_vectors.npy").exists()
        )
        loaded = HierarchicalGLiClass.load(tmp_path / "m")
        loaded._scorer, loaded._encoder = FakeScorer(), FakeEncoder()
        assert loaded.settings == m.settings and loaded.config == m.config
        assert loaded.predict_scores(data.test) == m.predict_scores(data.test)

    def test_config_checks(self):
        with pytest.raises(ConfigError, match="walks > 1"):
            HGLiClassConfig(walks=3)
        with pytest.raises(ConfigError, match="label_children must be"):
            HGLiClassConfig(label_children="all")
        assert HGLiClassConfig(label_children="relevance").needs_embeddings
        with pytest.raises(ConfigError, match="epochs must be None or at least 1"):
            HGLiClassConfig(epochs=0)
        assert not HGLiClassConfig().needs_embeddings


class TestEnsembleAndZeroShot:
    def test_ensemble(self, data, tmp_path):
        members = [model(data, seed=s) for s in (1, 2)]
        ens = HierarchicalGLiClass.ensemble(members, progress=False).fit(dev=data.dev)
        assert ens.threshold_tuned and len(ens.predict(data.test)) == 8
        with pytest.raises(ShelverError):
            HierarchicalGLiClass.ensemble([])

    def test_zero_shot_gliclass(self, data):
        zs = ZeroShotGLiClass(data.taxonomy, scorer=FakeScorer(), progress=False)
        assert not hasattr(zs.config, "label_children") and not zs.trains
        zs.fit(data.train, dev=data.dev)
        assert zs.trained_on is None and zs.label_counts is not None
        assert set(zs.settings) >= {"passes_per_doc", "dev_hf1"}

    @pytest.mark.parametrize("setting", [{"expand_thresholds": (0.05,)}, {"max_children": (3,)}])
    def test_zero_shot_tunes_its_own_grid(self, data, setting):
        zs = ZeroShotGLiClass(data.taxonomy, scorer=FakeScorer(), progress=False, dev_max=3)
        zs.tune(data.dev, **setting)
        assert zs.tuned_on == 3 and zs.predict(data.test)  # dev_max counts what was used
        with pytest.raises(ConfigError, match="has no setting 'bottom_up'"):
            zs.tune(data.dev, bottom_up=(0.6,))
        with pytest.raises(ConfigError, match="has no setting 'direct'"):
            ZeroShotGLiClass(data.taxonomy, scorer=FakeScorer(), direct=4)

    def test_zero_shot_tunes_on_training_documents_without_dev(self, data):
        zs = ZeroShotGLiClass(data.taxonomy, scorer=FakeScorer(), progress=False).fit(data.train)
        assert zs.tuned_on == 14


def test_embedding_similarity(data, tmp_path):
    m = shelver.EmbeddingSimilarity(data.taxonomy, encoder=FakeEncoder(), progress=False).fit(
        dev=data.dev
    )
    assert m.settings["hi"] >= m.settings["lo"]
    scores = m.predict_scores(["primes and number theory"])[0]
    assert scores["SM"] >= scores["SMN"] and scores["S"] >= scores["SM"]  # passed up the taxonomy
    m.save(tmp_path / "e")
    loaded = shelver.load(tmp_path / "e")
    loaded._encoder = FakeEncoder()
    assert loaded.predict_scores(["primes"]) == m.predict_scores(["primes"])
