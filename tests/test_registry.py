"""Tests of the registry, the catalogue and the recommended method."""

import pytest

import shelver
from shelver import LabelPrior, MethodNotAvailableError
from shelver.catalogue import CATALOGUE
from shelver.recommended import RECOMMENDED
from shelver.registry import method_info

KINDS = {"trained", "trained or zero-shot", "zero-shot", "few-shot", "combination"}


def test_catalogue_entries_are_complete():
    names, aliases = set(), set()
    for m in CATALOGUE:
        assert m.kind in KINDS and m.gpu in {"no", "recommended", "required"}
        assert m.implementation in {"native", "wrapped", "external"}
        assert m.summary.endswith(".") and m.paper and m.module.startswith("shelver.methods")
        assert m.name not in names
        names.add(m.name)
        for a in m.aliases:
            assert a not in aliases
            aliases.add(a)
    assert len(CATALOGUE) == 19


def test_available_methods_load_and_match_their_entry():
    for m in CATALOGUE:
        if m.status == "available":
            cls = m.load()
            assert cls.__name__ == m.cls and cls.info is m


def test_planned_methods_say_so():
    from shelver.registry import MethodInfo

    planned = MethodInfo(**{**method_info("hydra").__dict__, "status": "planned"})
    with pytest.raises(MethodNotAvailableError, match="planned"):
        planned.load()


def test_lookup_by_alias_and_class_name():
    assert method_info("prior") is method_info("label-prior") is method_info("LabelPrior")
    assert method_info("hgli").name == "hierarchical-gliclass"
    assert method_info("label_prior").name == "label-prior"


def test_unknown_method_suggests_a_match():
    with pytest.raises(MethodNotAvailableError, match="Did you mean 'hydra'"):
        method_info("hydr")


def test_create(taxonomy):
    assert isinstance(shelver.create("label-prior", taxonomy), LabelPrior)


def test_table():
    table = shelver.list_methods()
    text = repr(table)
    assert text.splitlines()[0].split()[:3] == ["method", "family", "kind"]
    assert "hierarchical-gliclass *" in text and "* recommended, settings may change" in text
    assert len(shelver.list_methods(available_only=True)) == sum(
        m.status == "available" for m in CATALOGUE
    )
    assert {m.family for m in shelver.list_methods(family="llm")} == {"llm"}
    assert table.to_frame().recommended.sum() == 1


def test_recommended_points_to_the_catalogue():
    assert RECOMMENDED.method in {m.name for m in CATALOGUE}
    assert RECOMMENDED.note == "recommended, settings may change"


def test_recommended_builds_the_recommended_preset(taxonomy):
    model = shelver.recommended(taxonomy)
    assert type(model).__name__ == "HierarchicalGLiClass" and model.preset == RECOMMENDED.preset


def test_import_stays_light():
    import subprocess
    import sys

    heavy = ("torch", "scipy", "pandas", "gliclass")
    code = f"import sys, shelver; print(any(m in sys.modules for m in {heavy!r}))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
