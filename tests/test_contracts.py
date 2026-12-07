"""Contracts that hold across the package: imports, keywords, determinism, saving and errors."""

import json
import subprocess
import sys

import pytest

import shelver
from shelver import (
    ConfigError,
    LabelPrior,
    ModelFolderError,
    NameMatch,
    Taxonomy,
    TaxonomyError,
    UnknownDocumentError,
)
from shelver.callbacks import Callback, notify
from shelver.config import RUNTIME_OPTIONS
from shelver.documents import LabelledDocument
from shelver.methods.llm import prompts


def test_import_loads_no_method_and_no_heavy_dependency():
    code = (
        "import sys, shelver\n"
        "families = [m for m in sys.modules if m.startswith('shelver.methods.')"
        " and m not in ('shelver.methods.base', 'shelver.methods.persistence')]\n"
        "heavy = [m for m in ('torch', 'pandas', 'scipy', 'sklearn', 'gliclass') if m in sys.modules]\n"
        "print(families, heavy)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[] []"


def test_every_exported_name_resolves():
    for name in shelver.__all__:
        assert getattr(shelver, name) is not None, name


@pytest.mark.parametrize("info", [m for m in shelver.list_methods() if m.status == "available"])
def test_config_fields_and_runtime_keywords_never_collide(info):
    cls = info.load()
    fields = set(cls.config_class.field_names())
    assert not fields & set(RUNTIME_OPTIONS), (info.name, fields & set(RUNTIME_OPTIONS))
    assert cls.tunable <= fields, (info.name, cls.tunable - fields)


def test_batch_size_keyword_sets_the_training_batch(data):
    model = shelver.FlatBert(data.taxonomy, batch_size=8, inference_batch_size=64)
    assert model.config.batch_size == 8 and model.runtime.inference_batch_size == 64


def test_ties_are_ordered_by_node_id_in_every_process(data):
    model = NameMatch(data.taxonomy).tune(data.dev)
    text = "Quantum physics of light, poetry and jazz."
    scores = model.predict_scores([text])[0]
    ties = [n for n, s in scores.items() if s == next(iter(scores.values()))]
    assert ties == sorted(ties)
    code = (
        "import shelver\n"
        "data = shelver.load_example()\n"
        "m = shelver.NameMatch(data.taxonomy).tune(data.dev)\n"
        f"print(list(m.predict_scores([{text!r}])[0]))"
    )
    orders = {
        subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env={"PYTHONHASHSEED": str(seed), "PATH": ""},
        ).stdout
        for seed in (1, 2, 3)
    }
    assert len(orders) == 1


def test_callbacks_all_run_after_one_asks_to_stop():
    seen = []

    class Stop(Callback):
        def on_epoch_end(self, model, epoch, logs):
            return True

    class Record(Callback):
        def on_epoch_end(self, model, epoch, logs):
            seen.append(epoch)

    assert notify([Stop(), Record()], None, 3, {}) is True and seen == [3]


class TestSaving:
    def test_refuses_a_folder_with_other_files(self, data, tmp_path):
        (tmp_path / "notes.txt").write_text("keep me")
        model = LabelPrior(data.taxonomy).fit(data.train, dev=data.dev)
        with pytest.raises(ModelFolderError, match="not empty and holds no saved model"):
            model.save(tmp_path)
        assert (tmp_path / "notes.txt").read_text() == "keep me"

    def test_replaces_a_saved_model(self, data, tmp_path):
        LabelPrior(data.taxonomy).fit(data.train, dev=data.dev).save(tmp_path / "m")
        (tmp_path / "m" / "stale.bin").write_text("old")
        LabelPrior(data.taxonomy).fit(data.train, dev=data.dev).save(tmp_path / "m")
        assert not (tmp_path / "m" / "stale.bin").exists()
        assert sorted(p.name for p in tmp_path.iterdir()) == ["m"]

    def test_non_ascii_nodes_and_strict_json(self, tmp_path):
        taxonomy = Taxonomy({"Ω": "ROOT", "Ω1": "Ω"}, names={"Ω": "Ωmega", "Ω1": "Straße"})
        docs = [{"id": str(i), "text": "x", "labels": ["Ω", "Ω1"]} for i in range(3)]
        LabelPrior(taxonomy).fit(docs, dev=docs).save(tmp_path / "m")
        state = json.loads((tmp_path / "m" / "shelver.json").read_text(encoding="utf-8"))
        assert state["known_nodes"] == ["Ω", "Ω1"]
        assert shelver.load(tmp_path / "m").taxonomy == taxonomy

    def test_load_takes_runtime_choices(self, data, tmp_path):
        LabelPrior(data.taxonomy).fit(data.train, dev=data.dev).save(tmp_path / "m")
        loaded = shelver.load(tmp_path / "m", device="cpu", inference_batch_size=4, progress=False)
        assert loaded.runtime.inference_batch_size == 4 and loaded.runtime.device == "cpu"


class TestTaxonomy:
    def test_round_trip_keeps_the_order(self, tmp_path):
        taxonomy = Taxonomy({"A": "ROOT", "A1": "A", "B": "ROOT"})
        taxonomy.to_tsv(tmp_path / "t.tsv")
        again = Taxonomy.from_tsv(tmp_path / "t.tsv")
        assert again == taxonomy and again.nodes == ("A", "A1", "B")

    def test_ids_that_merge_once_stripped(self):
        with pytest.raises(TaxonomyError, match="once spaces are removed"):
            Taxonomy({"A": "ROOT", "A ": "ROOT"})

    def test_label_set_queries_name_unknown_nodes(self, taxonomy):
        with pytest.raises(shelver.UnknownNodeError, match="not in the taxonomy"):
            taxonomy.is_closed(["NOPE"])
        assert taxonomy.most_specific(["S", "SM", "SMN", "A"]) == ("SMN", "A")


def test_labels_become_strings_whatever_their_container():
    assert LabelledDocument("a", "t", frozenset({1, 2})).labels == {"1", "2"}
    assert LabelledDocument("a", "t", [1, 2]).labels == {"1", "2"}


def test_unknown_document_ids_raise_a_shelver_error(data):
    with pytest.raises(UnknownDocumentError, match="no document with id 'zz'"):
        data.dev["zz"]
    predictions = LabelPrior(data.taxonomy).fit(data.train, dev=data.dev).predict(data.test)
    with pytest.raises(UnknownDocumentError, match="no prediction for document 'zz'"):
        predictions["zz"]


def test_prediction_files_name_the_line_of_a_bad_record(data, tmp_path):
    path = tmp_path / "p.jsonl"
    path.write_text('{"id": "1", "scores": []}\n{"id": "2"}\n')
    with pytest.raises(shelver.CorpusError, match="line 2: expected a record with 'id' and"):
        shelver.Predictions.read_jsonl(path, data.taxonomy)


def test_option_numbers_keep_their_width_above_99():
    labels, none = prompts.labels_for(120)
    assert {len(x) for x in labels} == {3} and none == "000"
    assert prompts.labels_for(12) == ([f"{i:02d}" for i in range(1, 13)], "00")


def test_epochs_zero_is_refused(data):
    with pytest.raises(ConfigError, match="epochs must be None or at least 1"):
        shelver.FlatBert(data.taxonomy, epochs=0)
