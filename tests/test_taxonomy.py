"""Tests of the taxonomy: construction, validation, queries, closure and growth."""

import pandas as pd
import pytest

from shelver import ROOT, Node, Taxonomy, TaxonomyError, UnknownNodeError


def write(tmp_path, text):
    path = tmp_path / "taxonomy.tsv"
    path.write_text(text)
    return path


class TestConstruction:
    def test_reads_the_example(self, taxonomy):
        assert len(taxonomy) == 15
        assert taxonomy.nodes_per_level == {1: 2, 2: 5, 3: 8}
        assert taxonomy.depth == 3
        assert repr(taxonomy) == "Taxonomy(15 nodes, 3 levels: 2 / 5 / 8)"

    def test_node(self, taxonomy):
        assert taxonomy["SMN"] == Node("SMN", "Number theory", "SM", 3)

    def test_children_keep_the_source_order(self, taxonomy):
        assert taxonomy.top_level == ("S", "A")
        assert taxonomy.children("SM") == ("SMN", "SMG")
        assert taxonomy.children("SMN") == ()

    def test_from_edges(self):
        t = Taxonomy.from_edges([("S", "SM"), ("SM", "SMN"), (None, "A")], names={"S": "Science"})
        assert t.parent("S") == ROOT and t.parent("A") == ROOT
        assert t.level("SMN") == 3
        assert t.name("S") == "Science" and t.name("SM") == "SM"

    def test_from_edges_rejects_two_parents(self):
        with pytest.raises(TaxonomyError, match="two parents"):
            Taxonomy.from_edges([("A", "C"), ("B", "C")])

    def test_from_frame(self):
        frame = pd.DataFrame(
            {"node": ["S", "SM"], "parent": [None, "S"], "name": ["Science", "Mathematics"]}
        )
        t = Taxonomy.from_frame(frame)
        assert t.parent("S") == ROOT and t.path_text("SM") == "Science > Mathematics"

    def test_from_paths(self):
        t = Taxonomy.from_paths(["Science > Mathematics > Number theory", "Science > Physics"])
        assert len(t) == 4
        assert t.name("Science > Mathematics") == "Mathematics"
        assert t.parent("Science > Physics") == "Science"

    def test_tsv_round_trip(self, taxonomy, tmp_path):
        taxonomy.to_tsv(tmp_path / "out.tsv")
        assert Taxonomy.from_tsv(tmp_path / "out.tsv") == taxonomy

    def test_gzip_round_trip(self, taxonomy, tmp_path):
        taxonomy.to_tsv(tmp_path / "out.tsv.gz")
        assert Taxonomy.from_tsv(tmp_path / "out.tsv.gz") == taxonomy

    def test_level_and_name_columns_are_optional(self, tmp_path):
        t = Taxonomy.from_tsv(write(tmp_path, "node\tparent\nA\tROOT\nB\tA\n"))
        assert t.level("B") == 2 and t.name("B") == "B"

    def test_order_of_rows_does_not_matter(self, tmp_path):
        t = Taxonomy.from_tsv(
            write(tmp_path, "node\tparent\tlevel\tname\nB\tA\t2\tb\nA\tROOT\t1\ta\n")
        )
        assert t.level("B") == 2


class TestValidation:
    def test_missing_parent_names_the_line(self, tmp_path):
        path = write(tmp_path, "node\tparent\tlevel\tname\nA\tROOT\t1\ta\nB\tAA\t2\tb\n")
        with pytest.raises(TaxonomyError, match=r"line 3: the parent 'AA'.*Did you mean 'A'"):
            Taxonomy.from_tsv(path)

    def test_wrong_level(self, tmp_path):
        path = write(tmp_path, "node\tparent\tlevel\tname\nA\tROOT\t1\ta\nB\tA\t1\tb\n")
        with pytest.raises(
            TaxonomyError, match="line 3: node 'B' has level 1, but its parent 'A' has level 1"
        ):
            Taxonomy.from_tsv(path)

    def test_duplicate_node(self, tmp_path):
        path = write(tmp_path, "node\tparent\nA\tROOT\nA\tROOT\n")
        with pytest.raises(TaxonomyError, match="line 3: node 'A' also appears on line 2"):
            Taxonomy.from_tsv(path)

    def test_cycle(self):
        with pytest.raises(TaxonomyError, match="cycle"):
            Taxonomy({"A": "B", "B": "A"})

    def test_reserved_root(self):
        with pytest.raises(TaxonomyError, match="reserved"):
            Taxonomy({"ROOT": "ROOT"})

    def test_missing_header(self, tmp_path):
        with pytest.raises(TaxonomyError, match="header"):
            Taxonomy.from_tsv(write(tmp_path, "A\tROOT\t1\ta\n"))

    def test_bad_level(self, tmp_path):
        with pytest.raises(TaxonomyError, match="not a number"):
            Taxonomy.from_tsv(write(tmp_path, "node\tparent\tlevel\nA\tROOT\tone\n"))


class TestQueries:
    def test_paths(self, taxonomy):
        assert taxonomy.ancestors("SMN") == ("SM", "S")
        assert taxonomy.path("SMN") == ("S", "SM", "SMN")
        assert taxonomy.path_text("SMN") == "Science > Mathematics > Number theory"
        assert taxonomy.descendants("S") == ("SM", "SP", "SB", "SMN", "SMG", "SPQ", "SPA", "SBG")

    def test_leaves(self, taxonomy):
        assert set(taxonomy.leaves) == {"SMN", "SMG", "SPQ", "SPA", "SBG", "AMJ", "ALP", "ALN"}
        assert taxonomy.is_leaf("SMN") and not taxonomy.is_leaf("SM")

    def test_close(self, taxonomy):
        assert taxonomy.close(["SMN", "ALP"]) == {"S", "SM", "SMN", "A", "AL", "ALP"}
        assert taxonomy.is_closed({"S", "SM"}) and not taxonomy.is_closed({"SM"})
        assert taxonomy.missing_ancestors({"SMN", "S"}) == [("SMN", "SM")]

    def test_unknown_node_suggests_a_match(self, taxonomy):
        with pytest.raises(UnknownNodeError, match="Did you mean 'SM', 'SMN' or 'SMG'") as info:
            taxonomy["SMM"]
        assert isinstance(info.value, KeyError)
        assert str(info.value).startswith("node 'SMM'")

    def test_maps(self, taxonomy):
        assert taxonomy.parent_map()["SMN"] == "SM"
        assert taxonomy.level_map()["S"] == 1

    def test_frame(self, taxonomy):
        frame = taxonomy.to_frame()
        assert list(frame.columns) == ["node", "parent", "level", "name"] and len(frame) == 15


class TestGrowth:
    def test_add_node(self, taxonomy):
        node = taxonomy.add_node("SPC", parent="SP", name="Cosmology")
        assert node == Node("SPC", "Cosmology", "SP", 3)
        assert taxonomy.version == 1
        assert taxonomy.children("SP")[-1] == "SPC"
        assert "1 added" in repr(taxonomy)

    def test_add_node_checks(self, taxonomy):
        with pytest.raises(TaxonomyError, match="already"):
            taxonomy.add_node("SP", parent="S")
        with pytest.raises(UnknownNodeError, match="Did you mean"):
            taxonomy.add_node("X", parent="SMM")

    def test_add_top_level_node(self, taxonomy):
        taxonomy.add_node("L", parent=ROOT, name="Law")
        assert taxonomy.level("L") == 1

    def test_without(self, taxonomy):
        smaller = taxonomy.without(["SP"])
        assert "SP" not in smaller and "SPQ" not in smaller and len(smaller) == 12
        assert "SP" in taxonomy

    def test_copy_is_independent(self, taxonomy):
        copy = taxonomy.copy()
        copy.add_node("X", parent="S")
        assert "X" not in taxonomy
