"""Tests of the command-line tool."""

import json

import pytest

from shelver.cli import main


def test_methods(capsys):
    assert main(["methods"]) == 0
    assert "hierarchical-gliclass *" in capsys.readouterr().out


def test_train_predict_evaluate(tmp_path, example_dir, capsys):
    model = tmp_path / "prior"
    assert (
        main(
            [
                "-q",
                "train",
                "label-prior",
                "--data",
                str(example_dir),
                "--out",
                str(model),
                "--set",
                "seed=3",
            ]
        )
        == 0
    )
    assert (model / "shelver.json").exists()
    out = tmp_path / "p.jsonl.gz"
    assert (
        main(["-q", "predict", str(model), str(example_dir / "test.jsonl"), "--out", str(out)]) == 0
    )
    capsys.readouterr()
    assert main(["-q", "evaluate", str(model), str(example_dir / "test.jsonl"), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["test_docs"] == 8 and "bands" in report


def test_evaluate_prediction_files_with_the_research_protocol(fixtures, example_dir, capsys):
    expected = json.loads((fixtures / "expected_metrics.json").read_text())
    args = [
        "-q",
        "evaluate",
        str(fixtures / "predictions.jsonl.gz"),
        str(example_dir / "test.jsonl"),
        "--dev-predictions",
        str(fixtures / "predictions_dev.jsonl.gz"),
        "--dev-gold",
        str(example_dir / "dev.jsonl"),
        "--json",
    ]
    assert main(args) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["threshold"] == expected["threshold"]
    assert out["dev_hf1"] == pytest.approx(expected["dev_hf1"], abs=1e-12)
    assert out["hf1"] == pytest.approx(expected["test"]["hf1"], abs=1e-12)


def test_errors_exit_with_2(fixtures, example_dir, capsys):
    args = [
        "-q",
        "evaluate",
        str(fixtures / "predictions.jsonl.gz"),
        str(example_dir / "test.jsonl"),
    ]
    assert main(args) == 2
    assert "needs a threshold" in capsys.readouterr().err


def test_bad_setting(tmp_path, example_dir, capsys):
    args = [
        "-q",
        "train",
        "label-prior",
        "--data",
        str(example_dir),
        "--out",
        str(tmp_path / "m"),
        "--set",
        "sed=3",
    ]
    assert main(args) == 2
    assert "Did you mean 'seed'" in capsys.readouterr().err
