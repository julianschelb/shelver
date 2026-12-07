# Development Guide

This guide covers the setup and the workflows for working on Shelver.

## Prerequisites

- Python 3.11 to 3.13
- Git

## Setup

```bash
git clone https://github.com/julianschelb/shelver.git
cd shelver
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install && pre-commit install --hook-type commit-msg
```

## Tests

```bash
poe test          # the fast tests: no downloads, a few seconds
poe test-slow     # CPU smoke tests with tiny models from the Hugging Face Hub
poe test-cov      # the fast tests with a coverage report
pytest -m gpu     # tests with the real models on a GPU; never run in CI
```

Tests are marked `slow` (tiny models, CPU) or `gpu` (real models). The default run leaves both out.

### Parity with the Research Evaluator

`tests/fixtures/tiny/expected_metrics.json` holds the output of the research evaluator on the
fixture predictions, and `tests/test_metrics_parity.py` checks Shelver against it. After a change of
the fixture, regenerate it from a checkout of the research repository, which the script only reads:

```bash
python tests/fixtures/make_parity_fixture.py --hmc /path/to/hierarchical-multilabel-classification
```

With `SHELVER_HMC_PATH` set to that checkout, the tests also run the research evaluator itself on
random predictions.

## Lint, Format and Types

```bash
poe lint          # ruff check
poe format        # ruff format
poe format-check  # ruff format --check
poe typecheck     # mypy
```

Ruff is pinned to the version that CI and pre-commit use, so the format check agrees everywhere.
The code conventions are in `AGENTS.md`.

## Documentation

```bash
poe docs          # live preview at http://127.0.0.1:8000
poe docs-build    # strict build into site/
```

## Continuous Integration

`.github/workflows/ci.yml` runs on every push and pull request to `main`:

| Job | Description |
|---|---|
| **Lint & Format** | ruff check and format check |
| **Type Check** | mypy on Python 3.12 |
| **Test** | pytest on Python 3.11 to 3.13, without the `slow` and `gpu` tests |
| **Slow Tests** | the `slow` tests on Python 3.12, with the Hugging Face cache kept between runs |
| **Docs Build** | `mkdocs build --strict` |
| **Package Build** | build the sdist and wheel, and check them with twine |

After all jobs pass on `main`, **Deploy Docs** publishes the documentation to the `gh-pages` branch.

## Releases

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/), which
[python-semantic-release](https://python-semantic-release.readthedocs.io/) reads:

| Prefix | Example | Version bump |
|---|---|---|
| `fix:` | `fix: keep the largest score of a duplicate node` | patch |
| `feat:` | `feat: add the hierarchical GLiClass` | minor |
| `feat!:` or `BREAKING CHANGE:` | `feat!: rename Corpus.split` | minor below 1.0.0, major after |
| `docs:`, `test:`, `refactor:`, `ci:`, `chore:` | `docs: explain the bands` | none |

After a green CI run on `main`, the **Release** workflow (`.github/workflows/release.yml`) bumps the
version in `pyproject.toml` and `src/shelver/__init__.py`, updates `CHANGELOG.md`, tags the commit
and creates a GitHub release. The upload to PyPI then waits for the owner's approval in the `pypi`
environment.

```bash
semantic-release version --print   # preview the next version
```

### One-Time Repository Settings

1. A repository secret `GH_TOKEN`: a fine-grained token with contents write access, for
   semantic-release.
2. A pending trusted publisher on pypi.org: project `shelver`, owner `julianschelb`, repository
   `shelver`, workflow `release.yml`, environment `pypi`.
3. A GitHub environment `pypi` with the owner as required reviewer.
4. GitHub Pages from the `gh-pages` branch, after the first docs deploy has created it.
5. The repository variable `RELEASE_ENABLED` set to `true`, once releases should start. Until then
   the Release workflow does nothing.

Create the `pypi` environment with its reviewer before adding the trusted publisher: GitHub creates a
missing environment on first use, without protection.

## Quick Reference

| Task | Command |
|---|---|
| Run tests | `poe test` |
| Slow tests | `poe test-slow` |
| Lint | `poe lint` |
| Format | `poe format` |
| Type check | `poe typecheck` |
| All pre-commit hooks | `pre-commit run --all-files` |
| Serve docs | `poe docs` |
| Build docs | `poe docs-build` |
| Preview next version | `semantic-release version --print` |
