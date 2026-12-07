# methods/lexical/annif.py
"""Annif: its tree-based linear classifier Omikuji, alone or averaged with its lexical MLLM backend.

Annif trains on a CPU (Suominen 2019). The taxonomy becomes a SKOS vocabulary (the name as
prefLabel, broader and narrower links), and two projects are trained: Omikuji with the Bonsai
settings of the Annif wiki, and MLLM, which matches node names in the text and uses the broader and
narrower nodes of a match as features. On the development set, Omikuji alone and the equal-weight
ensemble of both compete; a tie goes to Omikuji. The settings are those of the paper's runs
(``hmc/methods/annif/annif_adapter.py``). Annif runs through its command line in the same Python
environment; install it with ``pip install "shelver[lexical]"``.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import quote, unquote

from shelver.config import Config
from shelver.corpus import Corpus
from shelver.documents import LabelledDocument
from shelver.errors import ExternalMethodError, NotFittedError
from shelver.methods.base import Classifier
from shelver.predictions import top_scores
from shelver.registry import method_info
from shelver.taxonomy import ROOT, Taxonomy
from shelver.utils.extras import require
from shelver.utils.workdir import temporary_workdir

logger = logging.getLogger("shelver")

URI_BASE = "https://shelver.invalid/node/"  # a reserved domain: an identifier only, never resolved
VARIANTS = ("omikuji", "ensemble")
WS = re.compile(r"\s+")

# =============================================================================
# Config
# =============================================================================


@dataclass(frozen=True, kw_only=True)
class AnnifConfig(Config):
    """Settings of Annif, as in the paper's runs."""

    language: str = "en"
    """The language of the vocabulary labels."""
    analyzer: str = "snowball(english)"
    """Annif's analyzer, such as ``"snowball(german)"``."""
    limit: int = 200
    """The most nodes per document."""
    jobs: int = 4
    """Parallel jobs in training and prediction."""
    mllm_documents: int = 5000
    """Training documents of the MLLM backend (a seeded sample)."""


class Annif(Classifier):
    """Annif's Omikuji Bonsai, alone or averaged with MLLM; trains on a CPU."""

    info = method_info("annif")
    config_class: ClassVar[type[Config]] = AnnifConfig
    config: AnnifConfig

    def __init__(self, taxonomy: Taxonomy, config: AnnifConfig | None = None, **kwargs: Any):
        super().__init__(taxonomy, config, **kwargs)
        self.workdir: Path | None = None
        """The Annif projects and their data: a temporary folder after ``fit``, the model folder's
        ``annif/`` after ``load``."""
        self.variant = "omikuji"
        self.variants = list(VARIANTS)
        """The projects that trained: Omikuji, and the ensemble if MLLM trained too."""

    # ---------- Annif ----------

    def _work(self) -> Path:
        if self.workdir is None:
            raise NotFittedError("Annif is not trained yet: call fit(train, dev=...) first.")
        return self.workdir

    def _annif(self, *args: str) -> None:
        require("annif", extra="lexical", method="Annif")
        workdir = self._work()
        exe = (
            shutil.which("annif", path=str(Path(sys.executable).parent))
            or shutil.which("annif")
            or "annif"
        )
        env = dict(
            os.environ,
            ANNIF_PROJECTS=str(workdir / "projects.cfg"),
            ANNIF_DATADIR=str(workdir / "data"),
        )
        for name in (
            "RAYON_NUM_THREADS",
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
        ):
            env.setdefault(name, str(self.config.jobs))
        done = subprocess.run([exe, *args], env=env, capture_output=True, text=True)
        if done.returncode != 0:
            raise ExternalMethodError(
                f"annif {args[0]} failed. Annif's message ends with:\n{done.stderr[-2000:]}"
            )

    def _write_vocab(self, path: Path) -> None:
        from rdflib import Graph, Literal, Namespace, URIRef
        from rdflib.namespace import RDF, SKOS

        g = Graph()
        g.bind("skos", SKOS)
        g.bind("n", Namespace(URI_BASE))
        scheme = URIRef(URI_BASE.rstrip("/"))
        g.add((scheme, RDF.type, SKOS.ConceptScheme))
        for node in self.taxonomy.rows():
            c = URIRef(_uri(node.id))
            g.add((c, RDF.type, SKOS.Concept))
            g.add((c, SKOS.inScheme, scheme))
            g.add(
                (
                    c,
                    SKOS.prefLabel,
                    Literal(WS.sub(" ", node.name).strip() or node.id, lang=self.config.language),
                )
            )
            g.add((c, SKOS.notation, Literal(node.id)))
            if node.parent == ROOT:
                g.add((c, SKOS.topConceptOf, scheme))
            else:
                g.add((c, SKOS.broader, URIRef(_uri(node.parent))))
                g.add((URIRef(_uri(node.parent)), SKOS.narrower, c))
        g.serialize(destination=str(path), format="turtle")

    def _write_projects(self) -> None:
        c = self.config
        common = {"language": c.language, "vocab": "shelver", "limit": str(c.limit)}
        projects = {
            "omikuji": {
                "name": "Omikuji Bonsai",
                **common,
                "backend": "omikuji",
                "analyzer": c.analyzer,
                "cluster_balanced": "False",
                "cluster_k": "100",
                "max_depth": "3",
                "min_df": "1",
                "ngram": "1",
                "collapse_every_n_layers": "0",
            },
            "mllm": {
                "name": "MLLM",
                **common,
                "backend": "mllm",
                "analyzer": c.analyzer,
                "min_samples_leaf": "20",
                "max_leaf_nodes": "1000",
                "max_samples": "0.9",
                "use_hidden_labels": "False",
            },
            "ensemble": {
                "name": "Ensemble",
                **common,
                "backend": "ensemble",
                "sources": "omikuji:1,mllm:1",
            },
        }
        with open(self._work() / "projects.cfg", "w", encoding="utf-8") as f:
            for pid, params in projects.items():
                f.write(f"[{pid}]\n" + "".join(f"{k}={v}\n" for k, v in params.items()) + "\n")

    def _write_corpus(self, docs: Sequence[Any], path: Path) -> None:
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for d in docs:
                labels = (
                    " ".join(f"<{_uri(n)}>" for n in sorted(getattr(d, "labels", ())))
                    if isinstance(d, LabelledDocument)
                    else ""
                )
                f.write(f"{WS.sub(' ', d.text).strip() or '-'}\t{labels}\n")

    def _index(self, variant: str, corpus: Corpus) -> list[dict[str, float]]:
        with tempfile.TemporaryDirectory(prefix="shelver-annif-index-") as tmp:
            src, dst = Path(tmp) / "docs.tsv", Path(tmp) / "out.jsonl"
            self._write_corpus(list(corpus), src)
            self._annif(
                "index",
                "--force",
                "--no-include-doc",
                "--limit",
                str(self.config.limit),
                "--threshold",
                "0.0",
                "--output",
                str(dst),
                variant,
                str(src),
            )
            rows = [
                json.loads(line)
                for line in dst.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        if len(rows) != len(corpus):
            raise ExternalMethodError(
                f"annif index returned {len(rows)} results for {len(corpus)} documents; a text "
                "with tabs or line breaks may have split. Check the documents' texts."
            )
        return [
            top_scores(
                {_node(r["uri"]): min(1.0, max(0.0, float(r["score"]))) for r in row["results"]},
                None,
            )
            for row in rows
        ]

    # ---------- Hooks ----------

    def _train(self, train: Corpus, dev: Corpus | None, callbacks: Sequence[Any]) -> None:
        require("annif", extra="lexical", method="Annif")
        self.workdir = temporary_workdir(self, "shelver-annif-")
        (self.workdir / "data").mkdir()
        self._write_vocab(self.workdir / "vocab.ttl")
        self._write_projects()
        docs = list(train)
        self._write_corpus(docs, self.workdir / "train.tsv")
        k = min(self.config.mllm_documents, len(docs))
        sample = sorted(random.Random(self.config.seed).sample(range(len(docs)), k))
        self._write_corpus([docs[i] for i in sample], self.workdir / "mllm_train.tsv")
        self._annif("load-vocab", "--force", "shelver", str(self.workdir / "vocab.ttl"))
        self._annif(
            "train", "-j", str(self.config.jobs), "omikuji", str(self.workdir / "train.tsv")
        )
        try:
            self._annif(
                "train", "-j", str(self.config.jobs), "mllm", str(self.workdir / "mllm_train.tsv")
            )
            self.variants = list(VARIANTS)
        except ExternalMethodError as error:
            # MLLM needs enough positive and negative examples; on small data Omikuji works alone.
            reason = str(error).strip().splitlines()[-1]
            logger.warning("Annif: MLLM could not be trained, Omikuji is used alone (%s)", reason)
            self.variants = ["omikuji"]

    def _tune(self, dev: Corpus) -> dict[str, Any]:
        results = {v: self._threshold_for(dev, self._index(v, dev)) for v in self.variants}
        ensemble = results.get("ensemble", {"dev_hf1": -1.0})
        better = ensemble["dev_hf1"] > results["omikuji"]["dev_hf1"]
        self.variant = "ensemble" if better else "omikuji"
        return {
            "variant": self.variant,
            **results[self.variant],
            **{f"dev_hf1_{v}": r["dev_hf1"] for v, r in results.items()},
        }

    def _score(self, corpus: Corpus, *, top: int) -> list[dict[str, float]]:
        variant = self.settings.get("variant", self.variant)
        return [top_scores(s, top) for s in self._index(variant, corpus)]

    def _state(self) -> dict[str, Any]:
        return {"variants": list(self.variants), "variant": self.variant}

    def _set_state(self, state: Mapping[str, Any]) -> None:
        self.variants = list(state.get("variants") or ["omikuji"])
        self.variant = str(state.get("variant", "omikuji"))

    def _save_state(self, folder: Path) -> None:
        if self.workdir is not None:
            shutil.copytree(self.workdir, folder / "annif")

    def _load_state(self, folder: Path) -> None:
        if (folder / "annif").exists():
            self.workdir = folder / "annif"


def _uri(node: str) -> str:
    return URI_BASE + quote(node, safe="")


def _node(uri: str) -> str:
    return unquote(uri[len(URI_BASE) :])
