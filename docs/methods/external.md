# Methods in Their Own Environment

Four methods of the paper are large research codebases with old dependencies: MatchXML, UniDEC,
HiLL and RADAr. Shelver runs each of them out of process, in a Python environment of its own, behind
the same interface as every other method.

```python
from shelver import HiLL

model = HiLL(taxonomy).fit(train, dev=dev)
predictions = model.predict(["A study of the gaps between consecutive primes."])
model.save("hill-model/")
```

All four need a GPU in practice. They train a BERT encoder for many epochs, and HiLL needed 18.5 GPU
hours on PubMed.

## Setting Up an Environment

Shelver does not ship the original code. `shelver external setup` clones the original repository at
the commit of the paper's runs, applies our patches and installs the versions of the paper's runs in
a new virtual environment:

```bash
shelver external setup hill
shelver external status
```

Setup uses [uv](https://docs.astral.sh/uv/) when it is installed, since uv also installs the Python
version that a method needs. Without uv, that Python version must be on the PATH (for example
`python3.10` for HiLL). The environments live in `~/.cache/shelver/external/`. The environment
variable `SHELVER_EXTERNAL_HOME` moves them.

If you already have a checkout and an environment, register them instead:

```bash
shelver external register hill --code-dir ~/src/HILL --python ~/envs/hill/bin/python
```

The checkout must be at the pinned commit, with our patches applied. Without an environment, `fit`
raises an `ExternalMethodError` that names the setup command.

| Method | Original code | Commit | Python | Licence |
|---|---|---|---|---|
| MatchXML | https://github.com/huiyegit/MatchXML | `9a61512` | 3.8 | none given |
| UniDEC | https://github.com/the-catalyst/UniDEC | `e763851` | 3.11 | MIT in the README, no licence file |
| HiLL | https://github.com/Rooooyy/HILL | `85e90ff` | 3.10 | MIT |
| RADAr | https://github.com/yousef-younes/RADAr | `5cb2b78` | 3.12 | none given |

Check the licence of the original code before you use a method in your work.

## How It Works

`fit` writes the taxonomy, the training documents and the development documents in the
[data format](../data-format.md) to a temporary folder. It then runs our driver in the method's
environment. The driver trains the method, keeps the epoch with the best dev hF1, saves the model and
scores the development documents. Shelver tunes the threshold on these scores. `predict` runs the
driver again: it loads the saved model and scores the new documents. Data passes only through files,
so each environment may use its own Python and library versions.

`save` copies the trained model into the model folder, so a saved HiLL model holds the BERT weights
and the structure encoder. The output of every driver run is appended to `driver.log` in that folder.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `encoder` | `bert-base-uncased` | The encoder. The paper used `deepset/gbert-base` for GermEval. |
| `epochs` | the paper's rule | The epoch cap: about 400,000 training examples, between 10 and 20 epochs. |
| `patience` | the paper's rule | Epochs without a new best dev hF1 before training stops. |
| `options` | `()` | More options of the driver, as `"name=value"`. |

The batch size of prediction is a runtime choice, as for every method:
`HiLL(taxonomy, inference_batch_size=64)`.

`MatchXML` has one more setting, `tree`. With `"taxonomy"`, the default, it trains along the
taxonomy; with `"learned"`, along a label tree that it learns by clustering. `UniDEC` runs without
in-batch clustering, as in the paper's runs.

```python
from shelver import MatchXML

model = MatchXML(taxonomy, tree="learned", encoder="deepset/gbert-base").fit(train, dev=dev)
```

The `device` argument picks the GPU: `HiLL(taxonomy, device="cuda:1")` runs the driver on the second
GPU only, and `device="cpu"` hides every GPU from it.

## Findings of the Paper

HiLL was the best method on MultiEURLEX and PubMed in single-seed runs. RADAr and UniDEC fell
significantly below the flat baseline on the four large taxonomies, while UniDEC was significantly
above it in macro F1 there: it trades frequent nodes for rare ones. None of the four scores a node
without training documents.
