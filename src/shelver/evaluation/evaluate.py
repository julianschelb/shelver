# evaluation/evaluate.py
"""The evaluation functions: ``evaluate``, ``tune_threshold`` and ``compare``.

Example:
    ```python
    import shelver

    data = shelver.load_example()
    model = shelver.LabelPrior(data.taxonomy).fit(data.train, dev=data.dev)
    report = shelver.evaluate(model, data.test)
    print(report)                      # hP, hR, hF1, macro F1, per level, per band
    ```
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from shelver.corpus import Corpus
from shelver.errors import ConfigError, NotFittedError, did_you_mean
from shelver.evaluation import metrics
from shelver.evaluation.bands import band_scores
from shelver.evaluation.report import ComparisonTable, Report
from shelver.evaluation.thresholds import best_threshold, propagate
from shelver.inputs import as_corpus
from shelver.predictions import Predictions

# =============================================================================
# Evaluate
# =============================================================================


def evaluate(
    source: Any,
    test: Any,
    *,
    train: Corpus | Mapping[str, int] | None = None,
    threshold: float | None = None,
    bands: bool = True,
) -> Report:
    """Evaluate a model or its predictions on labelled documents.

    Args:
        source: A model (it predicts the documents and uses its own threshold) or
            ``Predictions``.
        test: The labelled documents, in any form that ``as_corpus`` accepts.
        train: The training documents (or their counts per node), for the scores per
            training-frequency band. A fitted model knows its counts already.
        threshold: A threshold that overrides the model's or the predictions'.
        bands: Compute the scores per band when training counts are known.

    Returns:
        The report.

    Raises:
        NotFittedError: If neither the predictions nor the call give a threshold.
    """
    if isinstance(source, Predictions):
        predictions = source
        taxonomy = source.taxonomy
        name = "predictions"
        counts = None
        if threshold is None and source.threshold is None:
            raise NotFittedError(
                "these predictions have no threshold. Pass threshold=..., or tune one on dev "
                "predictions with shelver.tune_threshold(dev_predictions, dev)."
            )
        chosen = threshold if threshold is not None else source.threshold
        threshold_source = "given" if threshold is not None else "of the predictions"
        test_corpus = as_corpus(test, taxonomy=taxonomy, labelled=True, what="test set")
    elif hasattr(source, "predict") and hasattr(source, "taxonomy"):
        taxonomy = source.taxonomy
        name = type(source).__name__
        counts = getattr(source, "label_counts", None)
        test_corpus = as_corpus(test, taxonomy=taxonomy, labelled=True, what="test set")
        predictions = source.predict(test_corpus)
        chosen = threshold if threshold is not None else source.threshold
        if threshold is not None:
            threshold_source = "given"
        elif getattr(source, "threshold_tuned", False):
            threshold_source = "tuned on dev"
        else:
            threshold_source = "default, not tuned"
    else:
        raise TypeError(f"evaluate takes a model or Predictions, not a {type(source).__name__}.")
    if train is not None:
        counts = train.label_counts() if isinstance(train, Corpus) else Counter(train)
    if chosen is None:
        raise NotFittedError(f"{name} has no threshold; pass threshold=... or tune one first.")
    return _report(
        predictions, test_corpus, float(chosen), threshold_source, name, counts if bands else None
    )


def _report(
    predictions: Predictions,
    test: Corpus,
    threshold: float,
    threshold_source: str,
    name: str,
    counts: Mapping[str, int] | None,
) -> Report:
    taxonomy = predictions.taxonomy
    parent, level = taxonomy.parent_map(), taxonomy.level_map()
    gold = {i: set(labels) for i, labels in test.gold().items()}
    preds = {p.id: list(p.scores.items()) for p in predictions}
    m = metrics.evaluate(preds, gold, parent, level, threshold)
    _, closed = metrics.predicted_sets(preds, threshold, parent, gold)
    band = None
    if counts is not None:
        band = band_scores(
            [(propagate(preds.get(i, ()), parent), g) for i, g in gold.items()], threshold, counts
        )
    return Report(
        name=name,
        n_docs=len(gold),
        threshold=threshold,
        threshold_source=threshold_source,
        hf1=m["hf1"],
        h_precision=m["h_precision"],
        h_recall=m["h_recall"],
        macro_f1=m["macro_f1"],
        macro_f1_per_level={int(k): v for k, v in m["macro_f1_per_level"].items()},
        nodes_per_level={int(k): v for k, v in m["nodes_per_level_test"].items()},
        inconsistency=m["inconsistency"],
        avg_predicted_nodes=m["avg_predicted_nodes"],
        docs_without_prediction=m["docs_without_prediction"],
        per_node={n: (v[0], v[1], v[2]) for n, v in m["per_node_tp_fp_fn"].items()},
        bands=band,
        taxonomy=taxonomy,
        train_counts=dict(counts) if counts is not None else None,
        documents=tuple((i, frozenset(closed[i]), frozenset(g)) for i, g in gold.items()),
    )


# =============================================================================
# Threshold
# =============================================================================


def tune_threshold(predictions: Predictions, dev: Any) -> tuple[float, float]:
    """The threshold of the research grid with the best hF1 on labelled documents.

    This is the protocol of the paper: tune one threshold on the development predictions and apply
    it to the test predictions.

    Example:
        ```python
        threshold, dev_hf1 = shelver.tune_threshold(dev_predictions, dev)
        report = shelver.evaluate(test_predictions.with_threshold(threshold), test)
        ```

    Returns:
        The threshold and the hF1 it reaches.
    """
    taxonomy = predictions.taxonomy
    dev_corpus = as_corpus(dev, taxonomy=taxonomy, labelled=True, what="development set")
    preds = {p.id: p.scores.items() for p in predictions}
    return best_threshold(preds, dev_corpus.gold(), taxonomy.parent_map())


# =============================================================================
# Compare
# =============================================================================


def compare(
    methods: Sequence[Any] | Mapping[str, Any],
    test: Any,
    *,
    train: Any = None,
    dev: Any = None,
    baseline: int | str = 0,
    resamples: int = 1000,
    seed: int = 13,
) -> ComparisonTable:
    """Fit, evaluate and compare several methods in one table.

    Methods that are not fitted yet are fitted on ``train`` and ``dev`` (zero-shot methods are
    tuned on ``dev``); fitted models and ``Predictions`` are used as they are. Every method is
    compared with the baseline by a paired bootstrap.

    Args:
        methods: Models or predictions, or a mapping of names to them.
        test: The labelled documents to evaluate on.
        train: The training documents, for methods that are not fitted yet and for the bands.
        dev: The development documents.
        baseline: The position or name of the baseline.
        resamples: Bootstrap resamples.
        seed: The seed of the bootstrap.

    Raises:
        ConfigError: For a baseline that is not one of the methods.

    Example:
        ```python
        table = shelver.compare([LabelPrior(taxonomy), other_model], test, train=train, dev=dev)
        print(table)
        ```
    """
    items = list(methods.items()) if isinstance(methods, Mapping) else _named(methods)
    names = tuple(n for n, _ in items)
    if isinstance(baseline, str):
        if baseline not in names:
            raise ConfigError(
                f"the baseline {baseline!r} is not one of the methods."
                f"{did_you_mean(baseline, names)} The methods are: {', '.join(names)}."
            )
        base = names.index(baseline)
    elif not 0 <= baseline < len(names):
        raise ConfigError(f"the baseline {baseline} is not a position among {len(names)} methods.")
    else:
        base = baseline
    reports = []
    for _, method in items:
        if not isinstance(method, Predictions) and not getattr(method, "is_fitted", True):
            method.fit(train, dev)
        reports.append(evaluate(method, test, train=train if isinstance(train, Corpus) else None))
    comparisons = {
        name: report.compare(reports[base], resamples=resamples, seed=seed)
        for k, (name, report) in enumerate(zip(names, reports))
        if k != base
    }
    return ComparisonTable(names, tuple(reports), base, comparisons)


def _named(methods: Sequence[Any]) -> list[tuple[str, Any]]:
    seen: Counter[str] = Counter()
    out = []
    for method in methods:
        name = "predictions" if isinstance(method, Predictions) else type(method).__name__
        seen[name] += 1
        out.append((name if seen[name] == 1 else f"{name} #{seen[name]}", method))
    return out
