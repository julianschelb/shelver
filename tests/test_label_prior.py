"""Tests of the method interface, run through the label prior, which needs no model download."""

import warnings

import pytest

import shelver
from shelver import (
    ConfigError,
    Corpus,
    CorpusError,
    LabelledDocument,
    LabelPrior,
    ModelFolderError,
    NotFittedError,
    ShelverError,
    ShelverWarning,
)


def bigger(train, copies=3):
    docs = [LabelledDocument(f"{d.id}-{k}", d.text, d.labels) for k in range(copies) for d in train]
    return Corpus(docs, taxonomy=train.taxonomy)


class TestFit:
    def test_fit_returns_the_model(self, data):
        model = LabelPrior(data.taxonomy, progress=False)
        assert model.fit(data.train, dev=data.dev) is model
        assert model.trained_on == 14 and model.tuned_on == 8 and model.threshold_tuned
        assert set(model.settings) == {"threshold", "dev_hf1"}

    def test_scores_are_the_training_shares(self, data):
        model = LabelPrior(data.taxonomy).fit(data.train, dev=data.dev)
        scores = model.predict_scores(["anything"])[0]
        assert scores["S"] == pytest.approx(11 / 14) and "SPA" not in scores

    def test_dev_is_held_out_when_missing(self, data, caplog):
        caplog.set_level("INFO", logger="shelver")
        model = LabelPrior(data.taxonomy, seed=4).fit(bigger(data.train))
        assert model.trained_on == 38 and model.tuned_on == 4
        assert "holding out 4 of 42 training documents (seed 4)" in caplog.text

    def test_too_few_documents_to_hold_out(self, data):
        with pytest.raises(CorpusError, match="too few to hold out"):
            LabelPrior(data.taxonomy).fit(data.train)

    def test_training_documents_are_required(self, data):
        with pytest.raises(ShelverError, match="learns from labelled documents"):
            LabelPrior(data.taxonomy).fit(dev=data.dev)

    def test_inputs_in_any_form(self, data, example_dir):
        model = LabelPrior(data.taxonomy).fit(
            str(example_dir / "train.jsonl"), dev=data.dev.to_records()
        )
        assert model.trained_on == 14

    def test_labels_are_checked_before_training(self, data):
        with pytest.raises(shelver.UnknownNodeError):
            LabelPrior(data.taxonomy).fit(
                [{"id": "a", "text": "x", "labels": ["NOPE"]}], dev=data.dev
            )

    def test_tune_rejects_training_settings(self, data):
        model = LabelPrior(data.taxonomy).fit(data.train, dev=data.dev)
        with pytest.raises(ConfigError, match="cannot change after training"):
            model.tune(data.dev, seed=3)

    def test_taxonomy_is_required(self, example_dir):
        with pytest.raises(TypeError, match="needs a Taxonomy or the path"):
            LabelPrior(["not", "a", "taxonomy"])
        assert len(LabelPrior(example_dir / "taxonomy.tsv").taxonomy) == 15


class TestPredict:
    def test_predictions(self, data):
        model = LabelPrior(data.taxonomy).fit(data.train, dev=data.dev)
        preds = model.predict(["one", "two"])
        assert len(preds) == 2 and preds.threshold == model.threshold
        assert preds[0].labels == preds[1].labels
        assert model.predict(["x"], threshold=0.99)[0].labels == ()

    def test_predict_before_training_raises(self, data):
        with pytest.raises(NotFittedError, match="LabelPrior is not trained yet"):
            LabelPrior(data.taxonomy).predict(["x"])

    def test_untuned_threshold_warns_once(self, data):
        model = LabelPrior(data.taxonomy)
        model._train(data.train, None, ())  # trained, but not tuned
        model.trained_on = len(data.train)
        with pytest.warns(ShelverWarning, match="default threshold 0.5, which is not tuned"):
            model.predict(["x"])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model.predict(["x"])

    def test_nodes_added_after_training(self, data):
        model = LabelPrior(data.taxonomy).fit(data.train, dev=data.dev)
        data.taxonomy.add_node("SPC", parent="SP", name="Cosmology")
        with pytest.warns(
            ShelverWarning, match=r"cannot score the 1 node\(s\) added after training \(SPC\)"
        ):
            preds = model.predict(["x"])
        assert "SPC" not in preds[0].scores

    def test_repr(self, data):
        model = LabelPrior(data.taxonomy)
        assert repr(model) == "LabelPrior(not trained; threshold 0.5 (default, not tuned))"
        model.fit(data.train, dev=data.dev)
        assert repr(model).startswith("LabelPrior(fitted on 14 documents; threshold")


class TestPersistence:
    def test_save_and_load(self, data, tmp_path):
        model = LabelPrior(data.taxonomy, seed=5).fit(data.train, dev=data.dev)
        model.save(tmp_path / "prior")
        for loaded in (LabelPrior.load(tmp_path / "prior"), shelver.load(tmp_path / "prior")):
            assert isinstance(loaded, LabelPrior)
            assert loaded.config == model.config and loaded.threshold == model.threshold
            assert loaded.taxonomy == model.taxonomy and loaded.label_counts == model.label_counts
            assert loaded.predict_scores(["x"]) == model.predict_scores(["x"])

    def test_saved_taxonomy_keeps_added_nodes(self, data, tmp_path):
        model = LabelPrior(data.taxonomy).fit(data.train, dev=data.dev)
        data.taxonomy.add_node("SPC", parent="SP")
        model.save(tmp_path / "m")
        loaded = shelver.load(tmp_path / "m")
        assert "SPC" in loaded.taxonomy
        with pytest.warns(ShelverWarning, match="added after training"):
            loaded.predict(["x"])

    def test_missing_folder(self, tmp_path):
        with pytest.raises(ModelFolderError, match="holds no saved model"):
            shelver.load(tmp_path)


def test_evaluate_shortcut(data):
    model = LabelPrior(data.taxonomy).fit(data.train, dev=data.dev)
    assert model.evaluate(data.test).hf1 == shelver.evaluate(model, data.test).hf1
