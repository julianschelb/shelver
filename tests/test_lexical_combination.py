"""Tests of the name match, Annif, the hybrid and the fusion."""

import importlib.util

import pytest

import shelver
from fakes import FakeEncoder
from shelver import Annif, EmbeddingSimilarity, Fusion, Hybrid, LabelPrior, NameMatch
from shelver.methods.combination.hybrid import mapped
from shelver.methods.lexical.name_match import NameMatcher, name_variants


class TestNameMatch:
    def test_variants(self):
        assert name_variants("Neoplasms, Glandular") >= {
            ("neoplasms", "glandular"),
            ("glandular", "neoplasms"),
        }
        assert ("fantasy",) in name_variants("Fantasy & Science Fiction (books)")
        assert name_variants("Art") == set()  # fewer than four letters

    def test_matcher(self, taxonomy):
        m = NameMatcher({n: taxonomy.name(n) for n in taxonomy.nodes})
        assert m.match("A book on number theory and some poetry.") == {"SMN", "ALP"}

    def test_zero_shot_and_trained(self, data):
        zs = NameMatch(data.taxonomy)
        assert zs.predict_scores(["Quantum physics of light."])[0] == {"SP": 1.0, "SPQ": 1.0}
        trained = NameMatch(data.taxonomy).fit(data.train, dev=data.dev)
        scores = trained.predict_scores(["Quantum physics of light."])[0]
        assert set(scores) == {"SP", "SPQ"} and all(0 < v <= 1 for v in scores.values())


class TestHybrid:
    def test_map_pins_the_decision(self):
        assert mapped(0.3, 0.4) < 1e-4 and mapped(0.4, 0.4) >= 0.99 and mapped(1.0, 0.4) == 1.0

    def test_routes_by_training_documents(self, data, tmp_path):
        trained = LabelPrior(data.taxonomy)
        zero_shot = EmbeddingSimilarity(data.taxonomy, encoder=FakeEncoder())
        hybrid = Hybrid(data.taxonomy, trained=trained, zero_shot=zero_shot, progress=False).fit(
            data.train, dev=data.dev
        )
        assert (
            trained.is_fitted
            and zero_shot.is_fitted
            and hybrid.settings["min_train_docs"] in hybrid.config.min_train_docs
        )
        assert shelver.evaluate(hybrid, data.test).n_docs == 8
        hybrid.save(tmp_path / "h")
        loaded = shelver.load(tmp_path / "h")
        loaded.members[1]._encoder = FakeEncoder()
        assert loaded.predict_scores(data.test) == hybrid.predict_scores(data.test)

    def test_needs_two_members(self, data):
        with pytest.raises(shelver.ConfigError, match="trained method and a zero-shot"):
            Hybrid(data.taxonomy).fit(data.train, dev=data.dev)


class TestFusion:
    def test_fusion(self, data, tmp_path):
        fusion = Fusion(
            data.taxonomy,
            members=[LabelPrior(data.taxonomy), NameMatch(data.taxonomy)],
            min_samples_leaf=2,
            max_iter=20,
        )
        fusion.fit(data.train, dev=data.dev)
        assert len(fusion.models) == 2 and fusion.settings["candidates"] > 0
        report = shelver.evaluate(fusion, data.test)
        assert report.inconsistency == 0.0
        fusion.save(tmp_path / "f")
        loaded = shelver.load(tmp_path / "f")
        assert loaded.predict_scores(data.test) == fusion.predict_scores(data.test)

    def test_features(self, data):
        fusion = Fusion(data.taxonomy, members=[NameMatch(data.taxonomy)])
        fusion.label_counts = data.train.label_counts()
        x, docs, nodes = fusion._features(shelver.Corpus.from_texts(["Number theory and poetry."]))
        assert (
            x.shape == (len(nodes), 14)
            and set(docs) == {0}
            and {"SMN", "SM", "S", "ALP"} <= set(nodes)
        )


@pytest.mark.slow
@pytest.mark.skipif(importlib.util.find_spec("annif") is None, reason="needs the lexical extra")
def test_annif(data, tmp_path):
    model = Annif(data.taxonomy, jobs=1, progress=False).fit(data.train, dev=data.dev)
    assert model.settings["variant"] in ("omikuji", "ensemble")
    before = model.predict_scores(data.test)
    model.save(tmp_path / "annif")
    assert shelver.load(tmp_path / "annif").predict_scores(data.test) == before
