# Examples

The scripts in the `examples/` folder of the repository run on the example dataset that ships with
Shelver, or on a dataset folder of your own.

| Script | What it shows |
|---|---|
| `train_500.py` | Train the hierarchical GLiClass on 500 documents and evaluate it |
| `zero_shot.py` | Tune zero-shot GLiClass on development documents, without training |
| `evaluate_dev.py` | Evaluate prediction files with the protocol of the paper |
| `new_nodes.py` | Add a node to the taxonomy of a trained model and score it |

```bash
python examples/train_500.py                     # the example dataset, the small model on a CPU
python examples/train_500.py my-data/ --model large
```
