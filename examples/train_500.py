"""Train the hierarchical GLiClass on 500 documents and compare it with the label prior.

Usage:
    python examples/train_500.py                      # the example dataset, the small model
    python examples/train_500.py my-data/ --model large --device cuda
"""

import argparse

import shelver


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", help="a dataset folder; default: the example dataset")
    ap.add_argument("--model", default="edge", help="GLiClass size: edge, base or large")
    ap.add_argument("--size", type=int, default=500, help="training documents")
    ap.add_argument("--seed", type=int, default=13, help="the draw of the training documents")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    data = shelver.load_dataset(a.folder) if a.folder else shelver.load_example()
    train = data.train.sample(min(a.size, len(data.train)), seed=a.seed)
    model = shelver.recommended(data.taxonomy, model=a.model, device=a.device)
    model.fit(train, dev=data.dev)
    print(model)

    prior = shelver.LabelPrior(data.taxonomy).fit(train, dev=data.dev)
    methods = {"hierarchical GLiClass": model, "label prior": prior}
    print(shelver.compare(methods, data.test, train=train, baseline=1))


if __name__ == "__main__":
    main()
