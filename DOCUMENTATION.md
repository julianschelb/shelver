# Documentation Guide

The documentation uses [MkDocs](https://www.mkdocs.org/) with the
[Material theme](https://squidfunk.github.io/mkdocs-material/) and
[mkdocstrings](https://mkdocstrings.github.io/) for the API reference.

## Quick Commands

```bash
poe docs          # serve locally at http://127.0.0.1:8000
poe docs-build    # strict build into site/
```

## Pages

| File | Content |
|---|---|
| `docs/index.md` | Home: the problem and who Shelver is for |
| `docs/getting-started.md` | Installation and a first model |
| `docs/choosing-a-method.md` | Which method for which situation, and the method table |
| `docs/methods/` | One page per method family |
| `docs/data-format.md` | The files Shelver reads and writes |
| `docs/evaluation.md` | The metrics of the paper |
| `docs/cli.md` | The command line |
| `docs/api/` | The API reference, generated from the docstrings |
| `docs/development.md` | Includes `DEVELOPMENT.md` |

## API Reference

The pages in `docs/api/` hold `::: shelver.module.Name` directives; mkdocstrings fills them from
the Google-style docstrings. To document a new public name, give it a docstring and add a
directive.

## Writing

Plain English, short sentences, no dashes as punctuation. Name the metric with every number, for
example "40.2 hF1".

## Publishing

CI deploys the documentation to the `gh-pages` branch after every green run on `main`.
