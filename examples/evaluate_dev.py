"""Evaluate prediction files with the protocol of the paper.

One threshold is tuned on the development predictions and applied to the test predictions. The
files are in the research format, so predictions of other tools can be evaluated the same way.

Usage:
    python examples/evaluate_dev.py
"""

import tempfile
from pathlib import Path

import shelver


def main() -> None:
    data = shelver.load_example()
    model = shelver.NameMatch(data.taxonomy).fit(data.train, dev=data.dev)
    with tempfile.TemporaryDirectory() as tmp:
        dev_file, test_file = Path(tmp) / "predictions_dev.jsonl.gz", Path(tmp) / "predictions.jsonl.gz"
        model.predict(data.dev).to_jsonl(dev_file)
        model.predict(data.test).to_jsonl(test_file)

        dev_predictions = shelver.Predictions.read_jsonl(dev_file, data.taxonomy)
        threshold, dev_hf1 = shelver.tune_threshold(dev_predictions, data.dev)
        print(f"threshold {threshold} (dev hF1 {100 * dev_hf1:.1f})")
        test_predictions = shelver.Predictions.read_jsonl(test_file, data.taxonomy, threshold=threshold)
        print(shelver.evaluate(test_predictions, data.test, train=data.train))


if __name__ == "__main__":
    main()
