# Evaluation

Shelver evaluates with the protocol of the paper. The code is a line-by-line port of the research
evaluator, and a test checks that both give the same numbers.

```python
report = shelver.evaluate(model, test)       # or evaluate(predictions, test)
print(report)
```

## The Threshold

A method gives every node a score. One global threshold, tuned on the development documents for
hierarchical F1, turns the scores into a prediction. The candidates are 0.01 to 0.99 in steps of
0.01, plus eight small values for methods whose scores are not probabilities. A node is predicted if
its score reaches the threshold, and all its ancestors are added.

```python
threshold, dev_hf1 = shelver.tune_threshold(dev_predictions, dev)
```

## The Metrics

- **Hierarchical F1 (hF1)** is the main metric. It is the F1 over the (document, node) pairs of
  the predicted and gold sets after all ancestors are added, counted over all documents together.
  It is dominated by the frequent nodes near the top of the taxonomy. **hP** and **hR** are its
  precision and recall.
- **Macro F1** is the mean F1 over all nodes that occur in the gold labels. It gives deep and rare
  nodes the same weight as frequent ones. The report also gives it per level.
- **Inconsistency** is the share of documents whose thresholded prediction contains a node without
  its parent, before the ancestors are added. Methods that multiply decisions along the path, or
  that pass scores up the taxonomy, have none.

hF1 and macro F1 are computed after the ancestors are added, so an inconsistent prediction is not
penalised twice.

## Training-Frequency Bands

With the training documents known, the report also scores the nodes by how many training documents
they have: none, 1 to 9, 10 to 99, and 100 or more. Each band has a precision, a recall and an F1
at the threshold, and an average precision (AP) that needs no threshold. The first band shows
whether a method can find nodes it was never trained on.

```python
report = shelver.evaluate(predictions, test, train=train)   # a fitted model knows its counts
report.bands["0"].recall
```

## Comparing Methods

`Report.compare` runs a paired bootstrap over the documents (1,000 resamples). It gives the
difference of hF1, of macro F1 and of the F1 of every band, with 95% intervals.

```python
print(report.compare(other_report))
print(shelver.compare([model_a, model_b], test, train=train, dev=dev))
```
