# cli.py
"""The command-line tool: ``shelver methods``, ``train``, ``predict``, ``evaluate`` and ``external``.

Examples:
    ```bash
    shelver methods
    shelver train label-prior --data my-data/ --out prior/
    shelver predict prior/ new.jsonl --out predictions.jsonl.gz
    shelver evaluate prior/ my-data/test.jsonl
    shelver evaluate predictions.jsonl.gz test.jsonl --taxonomy taxonomy.tsv \\
        --dev-predictions predictions_dev.jsonl.gz --dev-gold dev.jsonl
    shelver external setup hill
    ```
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from shelver.errors import ShelverError
from shelver.methods.external.environments import SPECS
from shelver.predictions import TOP_NODES


class UsageError(ShelverError, ValueError):
    """A command line that misses an argument or combines arguments that do not fit."""


# =============================================================================
# Commands
# =============================================================================


def _methods(args: argparse.Namespace) -> int:
    from shelver.registry import methods

    print(methods(available_only=args.available, family=args.family))
    return 0


def _train(args: argparse.Namespace) -> int:
    from shelver.corpus import Corpus
    from shelver.datasets import load_dataset
    from shelver.registry import get_method
    from shelver.taxonomy import Taxonomy

    taxonomy, train, dev = None, None, None
    if args.data:
        data = load_dataset(args.data)
        taxonomy, train, dev = data.taxonomy, data.train, data.dev
    if args.taxonomy:
        taxonomy = Taxonomy.from_tsv(args.taxonomy)
    if taxonomy is None:
        raise UsageError("give the taxonomy: --data FOLDER or --taxonomy taxonomy.tsv.")
    if args.train:
        train = Corpus.from_jsonl(args.train, taxonomy=taxonomy)
    if args.dev:
        dev = Corpus.from_jsonl(args.dev, taxonomy=taxonomy)
    cls = get_method(args.method)
    overrides = dict(_setting(s) for s in args.set)
    model = cls(taxonomy, preset=args.preset, device=args.device, **overrides)
    model.fit(train, dev)
    folder = model.save(args.out)
    print(model)
    print(f"saved to {folder}")
    return 0


def _predict(args: argparse.Namespace) -> int:
    from shelver.corpus import Corpus
    from shelver.methods.base import load

    model = load(args.model, device=args.device)
    docs = Corpus.from_jsonl(args.input)
    predictions = model.predict(docs, threshold=args.threshold, top=args.top)
    predictions.to_jsonl(args.out, top=args.top, labels=True)
    print(f"{predictions!r}, written to {args.out}")
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    from shelver.corpus import Corpus
    from shelver.evaluation import evaluate, tune_threshold
    from shelver.methods.base import load
    from shelver.predictions import Predictions
    from shelver.taxonomy import Taxonomy

    source = Path(args.source)
    train = None
    extra: dict[str, Any] = {}
    if (source / "shelver.json").exists():
        model = load(source, device=args.device)
        if args.train:
            train = Corpus.from_jsonl(args.train, taxonomy=model.taxonomy)
        report = evaluate(model, args.gold, train=train, threshold=args.threshold)
    else:
        taxonomy_file = (
            Path(args.taxonomy) if args.taxonomy else Path(args.gold).parent / "taxonomy.tsv"
        )
        if not taxonomy_file.exists():
            raise UsageError(f"no taxonomy at {taxonomy_file}; pass --taxonomy taxonomy.tsv.")
        taxonomy = Taxonomy.from_tsv(taxonomy_file)
        predictions = Predictions.read_jsonl(source, taxonomy)
        threshold = args.threshold
        if threshold is None:
            if not (args.dev_predictions and args.dev_gold):
                raise UsageError(
                    "a prediction file needs a threshold: pass --threshold, or --dev-predictions "
                    "and --dev-gold to tune one on the development set (the paper's protocol)."
                )
            dev_predictions = Predictions.read_jsonl(args.dev_predictions, taxonomy)
            dev = Corpus.from_jsonl(args.dev_gold, taxonomy=taxonomy)
            threshold, dev_hf1 = tune_threshold(dev_predictions, dev)
            extra = {"dev_hf1": dev_hf1, "dev_docs": len(dev)}
        if args.train:
            train = Corpus.from_jsonl(args.train, taxonomy=taxonomy)
        report = evaluate(predictions, args.gold, train=train, threshold=threshold)
    if args.json:
        print(json.dumps({**report.to_dict(), **extra}))
    else:
        if extra:
            print(
                f"threshold tuned on {extra['dev_docs']:,} dev documents "
                f"(dev hF1 {100 * extra['dev_hf1']:.1f})"
            )
        print(report)
    return 0


# =============================================================================
# Parser
# =============================================================================


def build_parser() -> argparse.ArgumentParser:
    """The argument parser of the ``shelver`` command."""
    parser = argparse.ArgumentParser(
        prog="shelver",
        description="Assign documents to the nodes of a taxonomy: train, predict, evaluate.",
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="only print results")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("methods", help="list the methods with their data and GPU needs")
    p.add_argument("--available", action="store_true", help="only methods of this version")
    p.add_argument("--family", help="only one family, such as zero-shot")
    p.set_defaults(func=_methods)

    p = sub.add_parser("train", help="train or tune a method and save the model")
    p.add_argument("method", help="a registry name, such as hierarchical-gliclass")
    p.add_argument("--data", help="a dataset folder with taxonomy.tsv, train.jsonl, dev.jsonl")
    p.add_argument("--taxonomy", help="taxonomy.tsv (instead of --data, or to override it)")
    p.add_argument("--train", help="training documents (JSONL)")
    p.add_argument("--dev", help="development documents (JSONL)")
    p.add_argument("--out", required=True, help="the folder to save the model to")
    p.add_argument("--preset", help="a preset of the method (default: its default preset)")
    p.add_argument(
        "--set", action="append", default=[], metavar="NAME=VALUE", help="a setting; repeatable"
    )
    p.add_argument("--device", default="auto")
    p.set_defaults(func=_train)

    p = sub.add_parser("predict", help="score documents with a saved model")
    p.add_argument("model", help="the folder of a saved model")
    p.add_argument("input", help="documents (JSONL with id and text)")
    p.add_argument("--out", required=True, help="the prediction file, such as predictions.jsonl.gz")
    p.add_argument("--threshold", type=float, help="a threshold instead of the model's")
    p.add_argument("--top", type=int, default=TOP_NODES, help="nodes kept per document")
    p.add_argument("--device", default="auto")
    p.set_defaults(func=_predict)

    p = sub.add_parser("evaluate", help="evaluate a saved model or a prediction file")
    p.add_argument("source", help="a saved model folder or a prediction file")
    p.add_argument("gold", help="labelled documents (JSONL)")
    p.add_argument("--taxonomy", help="taxonomy.tsv for a prediction file")
    p.add_argument("--threshold", type=float, help="the decision threshold")
    p.add_argument("--dev-predictions", help="development predictions, to tune the threshold")
    p.add_argument("--dev-gold", help="labelled development documents, to tune the threshold")
    p.add_argument("--train", help="training documents, for the frequency bands")
    p.add_argument("--json", action="store_true", help="print the metrics as JSON")
    p.add_argument("--device", default="auto")
    p.set_defaults(func=_evaluate)

    p = sub.add_parser("external", help="environments of the out-of-process methods")
    p.add_argument("action", choices=["setup", "register", "status"])
    p.add_argument("method", nargs="?", choices=sorted(SPECS))
    p.add_argument(
        "--code-dir", help="register: a checkout of the original code at the pinned commit"
    )
    p.add_argument("--python", help="register: the Python of an existing environment")
    p.add_argument(
        "--python-version", help="setup: a Python version instead of that of the paper's runs"
    )
    p.set_defaults(func=_external)
    return parser


def _external(args: argparse.Namespace) -> int:
    from shelver.methods.external import environments as environment

    if args.action == "status":
        for name, state in environment.status().items():
            print(f"{name:10}{state}")
        return 0
    if not args.method:
        raise UsageError(f"name the method: shelver external {args.action} hill")
    if args.action == "register":
        if not (args.code_dir and args.python):
            raise UsageError("register needs --code-dir and --python.")
        env = environment.register(args.method, args.code_dir, args.python)
    else:
        print(f"setting up {args.method}: cloning, patching and installing (this takes a while)")
        env = environment.setup(args.method, python=args.python_version)
    print(f"{args.method}: {env.code_dir} with {env.python}")
    return 0


def _setting(text: str) -> tuple[str, Any]:
    if "=" not in text:
        raise UsageError(f"--set takes NAME=VALUE, not {text!r}.")
    name, raw = text.split("=", 1)
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = raw
    return name.strip(), tuple(value) if isinstance(value, list) else value


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; returns the exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO, format="%(message)s")
    try:
        return int(args.func(args))
    except ShelverError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
