"""Tests of the out-of-process methods with a fake driver: environments, the train and predict
commands, the files they exchange, and persistence."""

import json
import sys
import textwrap

import pytest

import shelver
from shelver import ExternalMethodError, HiLL, MatchXML, UniDEC
from shelver.methods.external import environments as environment

FAKE_DRIVER = textwrap.dedent(
    """
    import argparse, gzip, json, os, shutil
    p = argparse.ArgumentParser()
    p.add_argument("command"); p.add_argument("--method"); p.add_argument("--code-dir"); p.add_argument("--model-dir")
    p.add_argument("--data"); p.add_argument("--encoder"); p.add_argument("--epochs"); p.add_argument("--patience")
    p.add_argument("--seed"); p.add_argument("--option", action="append", default=[]); p.add_argument("--input")
    p.add_argument("--output"); p.add_argument("--batch-size")
    a = p.parse_args()
    os.makedirs(a.model_dir, exist_ok=True)
    def score(path, out):
        names = {}
        for line in open(os.path.join(a.model_dir, "taxonomy.tsv")).read().splitlines()[1:]:
            node, _, _, name = line.split("\\t")
            names[node] = name.lower()
        with gzip.open(out, "wt") as f:
            for line in open(path):
                r = json.loads(line)
                s = [[n, 0.9] for n, name in names.items() if name in r["text"].lower()]
                f.write(json.dumps({"id": r["id"], "scores": s}) + "\\n")
    if a.command == "train":
        shutil.copy(os.path.join(a.data, "taxonomy.tsv"), os.path.join(a.model_dir, "taxonomy.tsv"))
        json.dump(vars(a), open(os.path.join(a.model_dir, "args.json"), "w"))
        score(os.path.join(a.data, "dev.jsonl"), os.path.join(a.model_dir, "predictions_dev.jsonl.gz"))
    else:
        score(a.input, a.output)
    """
)


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    monkeypatch.setenv("SHELVER_EXTERNAL_HOME", str(tmp_path / "home"))
    driver = tmp_path / "driver.py"
    driver.write_text(FAKE_DRIVER)
    monkeypatch.setattr(
        "shelver.methods.external.base.driver_command",
        lambda env, *args: [env.python, str(driver), *args],
    )
    code = tmp_path / "code"
    code.mkdir()
    for method in ("hill", "unidec", "matchxml"):
        environment.register(method, code, sys.executable)
    return tmp_path


def test_missing_environment_says_how_to_set_it_up(tmp_path, monkeypatch, data):
    monkeypatch.setenv("SHELVER_EXTERNAL_HOME", str(tmp_path))
    with pytest.raises(ExternalMethodError, match="shelver external setup hill"):
        environment.environment("hill")
    assert environment.status()["radar"] == "not set up"


def test_fit_predict_save_load(fake_env, data, tmp_path):
    model = HiLL(data.taxonomy, epochs=2, progress=False).fit(data.train, dev=data.dev)
    args = json.loads((model.model_dir / "model" / "args.json").read_text())
    assert (
        args["epochs"] == "2"
        and args["encoder"] == "bert-base-uncased"
        and args["method"] == "hill"
    )
    assert model.threshold_tuned
    scores = model.predict_scores(["Some poetry about jazz."])[0]
    assert set(scores) == {"ALP", "AMJ"}
    model.save(tmp_path / "saved")
    loaded = shelver.load(tmp_path / "saved")
    assert loaded.predict_scores(["Some poetry about jazz."]) == [scores]


def test_the_temporary_model_folder_goes_with_the_model(fake_env, data):
    import gc

    model = HiLL(data.taxonomy, epochs=1, progress=False).fit(data.train, dev=data.dev)
    folder = model.model_dir
    assert folder is not None and folder.exists()
    del model
    gc.collect()
    assert not folder.exists()


def test_options_of_the_paper_runs(fake_env, data):
    unidec = UniDEC(data.taxonomy, epochs=1, progress=False).fit(data.train, dev=data.dev)
    args = json.loads((unidec.model_dir / "model" / "args.json").read_text())
    assert args["option"] == ["cl_start=999"]
    matchxml = MatchXML(data.taxonomy, epochs=1, tree="learned", progress=False).fit(
        data.train, dev=data.dev
    )
    args = json.loads((matchxml.model_dir / "model" / "args.json").read_text())
    assert args["option"] == ["tree=learned"]


def test_driver_failure_shows_the_log(fake_env, data, monkeypatch):
    monkeypatch.setattr(
        "shelver.methods.external.base.driver_command",
        lambda env, *args: [env.python, "-c", "import sys; print('boom'); sys.exit(3)"],
    )
    with pytest.raises(ExternalMethodError, match="exit 3"):
        HiLL(data.taxonomy, epochs=1).fit(data.train, dev=data.dev)


def test_cli_status(capsys, tmp_path, monkeypatch):
    monkeypatch.setenv("SHELVER_EXTERNAL_HOME", str(tmp_path))
    from shelver.cli import main

    assert main(["external", "status"]) == 0
    assert "hill      not set up" in capsys.readouterr().out
