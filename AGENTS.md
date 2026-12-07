# AGENTS.md

Code conventions for Shelver. The templates are the sibling packages **locisimiles** and
**retexo**: their source and their `pyproject.toml` are the reference for how code in this
repository is formatted and organised. `DESIGN.md` describes the architecture.

Public names are never renamed without a deprecation. Every module in `src/` carries a prose
docstring that explains its design; that prose is content, so move it with the code it describes and
do not shorten it. Run the tests after each structural change.

## Tooling

- Ruff lint plus `ruff format`; line length **100**; `target-version = "py310"`.
- Lint select: `E, W, F, I, UP, B, SIM`; ignores: `E501, E702, SIM108, B905, UP006, UP007, UP035,
  UP045`.
- isort with `known-first-party = ["shelver", "shelver_gui"]`; per-file ignores: `tests/*` relaxes
  `B, SIM`; `src/**/__init__.py` allows `F401` re-exports.
- Ruff is pinned to the version of CI and pre-commit (0.15.1).
- Mypy with `check_untyped_defs`; `poe typecheck` must pass.
- Poe tasks `lint`, `format`, `format-check`, `typecheck` and `test` run over `src/` and `tests/`.

## File Layout

- The first line is a path comment **relative to the package**, then the module docstring:
  ```python
  # evaluation/metrics.py
  """One-sentence summary of the module."""
  ```
  (not `# shelver/evaluation/metrics.py`).
- Imports: `from __future__ import annotations` first, then stdlib, third-party, first-party, with
  one blank line between groups. Heavy dependencies (`torch`, `transformers`, `gliclass`, `pandas`,
  `scipy`, optional extras) are imported inside the functions that need them, so that
  `import shelver` stays fast; a test checks this.
- Major classes and file sections are separated by full-width `#` banners with a title; smaller
  groups inside a file or class use `# ---------- Name ----------` lines.
- **A class with many methods is grouped, not flat**: banner-labelled sections inside the class
  (for example construction, queries, export), each preceded by a blank line.
- One concern per file: when a file passes about 400 lines or holds more than one major class plus
  its helpers, split it.
- `__init__.py` files re-export the public API and list the exported names in the module docstring.
- Methods live in `src/shelver/methods/<family>/`, one family per folder, each with its own config
  dataclass and an entry in `src/shelver/catalogue.py`.
- `src/shelver/methods/external/drivers/` is the exception: these scripts run in the environments of
  MatchXML, UniDEC, HiLL and RADAr (Python 3.8 and later), keep the style of the research drivers,
  and are excluded from ruff and mypy. Changes to them are marked with a `shelver:` comment.

## Docstrings

- Every module, class and public function or method has one.
- First line: a one-sentence summary that fits on one line. Then short paragraphs for the why and
  how.
- Google-style sections where they apply: `Args:`, `Returns:`, `Raises:`, `Attributes:`, each
  entry on its own indented line as `name: description`.
- Config fields carry an attribute docstring (a string literal right below the field), which
  mkdocstrings shows.
- Runnable examples in fenced code blocks; inline code in double backticks (``model.fit()``), not
  Sphinx roles.

## Naming and Typing

- Classes in PascalCase; functions and variables in snake_case; private helpers with a leading
  underscore; constants in UPPER_CASE.
- Configs are frozen dataclasses with keyword-only fields and sensible defaults
  (`@dataclass(frozen=True, kw_only=True)`), subclasses of `shelver.config.Config`.
- Result objects (`Prediction`, `Report`, ...) are frozen dataclasses with a readable `__repr__`.
- Type hints use `X | None` and the `collections.abc` types.
- Contracts are abstract base classes (`Classifier`); method code receives a `Corpus` only, never a
  raw input format: `shelver.inputs.as_corpus` converts everything.

## Errors

- Every deliberate error is a subclass of `ShelverError` and of the fitting built-in exception.
- Messages name the document, file, line or node, and end with what to do
  (`did_you_mean` suggests close matches).
- Validate early: in `Taxonomy`, `Corpus` and `as_corpus`, before any model is loaded.

## Comments

- Sparingly; they explain intent and are full sentences in sentence case.
- No commented-out code, no change logs in comments.

## Writing

Docs and messages in plain English, Loci Similes style: short sentences, no dashes as punctuation.
Name the metric with every number ("40.2 hF1", never a bare "40.2").

## Terminology

Keep the paper's names stable in code, docs and messages:

- a **taxonomy** is a tree of **nodes**; the implicit root is `ROOT`; a node has a **level**
  (1 for the top level), a **parent**, **children** and a **path** (its ancestors and itself);
- a **document** has **labels**, which are **ancestor-closed**;
- a method gives every node a **score**; one **threshold**, tuned on the **development set**
  (`dev`), turns scores into predicted labels;
- the GLiClass methods make **decisions** on the children of a node during a **walk** from the
  root;
- **training-frequency bands** group nodes by their training documents: 0, 1 to 9, 10 to 99, 100
  or more.

## Git

Conventional Commits (`feat:`, `fix:`, `docs:`, ...), which semantic-release reads. No mentions of
AI tools in commits, files or comments.
