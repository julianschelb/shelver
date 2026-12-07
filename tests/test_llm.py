"""Tests of the LLM methods with a fake engine: prompts, the answer grammar, the walk, the
retrieval-augmented prompts, the node descriptions and the agent's tool loop."""

import re

import pytest

import shelver
from fakes import FakeEncoder, FakeLLM
from shelver import LLMAgent, LLMRetrievalTraversal, LLMTraversal
from shelver.errors import ConfigError
from shelver.methods.llm import prompts
from shelver.methods.llm.traversal import Traversal, path_product, shaped


class TestPrompts:
    def test_labels_and_regex(self):
        labels, none = prompts.labels_for(12)
        assert labels[0] == "01" and none == "00"
        rx = re.compile(prompts.answer_regex(labels, none, 3))
        assert (
            rx.fullmatch("00") and rx.fullmatch("01, 12, 03") and not rx.fullmatch("01, 02, 03, 04")
        )
        assert not re.fullmatch(prompts.answer_regex(["1", "2"], "0", 10, allow_none=False), "0")
        assert prompts.max_answer_tokens(labels, 10) == 44

    def test_parse_answer(self):
        # tokens "1", ", ", "3" and the end token: the separator belongs to the item after it
        out = prompts.parse_answer(["1", ", ", "3", ""], [0.9, 0.5, 0.8, 1.0], ["1", "2", "3"])
        assert out == {"1": 0.9, "3": pytest.approx(0.4)}
        assert prompts.parse_answer(["0", ""], [0.7, 1.0], ["1"]) == {}

    def test_chunks_balance_characters(self):
        parts = prompts.chunks(list("abcdef"), 4, [10, 10, 10, 10, 50, 10], max_chars=50)
        assert (
            sum(len(p) for p in parts) == 6 and len(parts) == 2 and all(len(p) <= 4 for p in parts)
        )

    def test_option_text_cuts_the_ancestors_first(self, taxonomy):
        assert prompts.option_text(taxonomy, "SMN") == "Science > Mathematics > Number theory"
        cut = prompts.option_text(taxonomy, "SMN", limit=25)
        assert cut.endswith("> Number theory") and len(cut) <= 25

    def test_leaf_paths(self, taxonomy):
        assert (
            prompts.leaf_paths(taxonomy, ["S", "SM", "SMN", "A"])
            == "Arts; Science > Mathematics > Number theory"
        )

    def test_messages(self, taxonomy):
        messages, labels, none = prompts.build_messages(
            taxonomy, "a text", "S", ["SM", "SP"], allow_none=True
        )
        assert labels == ["1", "2"] and none == "0"
        assert (
            'belongs to the category "Science"' in messages[1]["content"]
            and "answer 0" in messages[1]["content"]
        )


class TestTraversal:
    def test_path_product_and_shaping(self, taxonomy):
        scores = path_product(taxonomy, {"S": 0.9, "SM": 0.5})
        assert scores["SM"] == pytest.approx(0.45)
        assert shaped({"a": 0.5, "b": 0.25}, 2.0, True) == {"a": 1.0, "b": 0.25}

    def test_replay_equals_the_walk(self, data):
        config = shelver.LLMConfig()
        backend = FakeLLM()
        walk = Traversal(data.taxonomy, config)
        docs = dict(zip(data.dev.ids, data.dev.texts))
        loose = walk.run(backend, docs, 0.1, 5)
        calls = len(backend.prompts)
        strict = walk.run(None, docs, 0.3, 3)
        assert len(backend.prompts) == calls and set(strict) == set(loose)
        fresh = Traversal(data.taxonomy, config).run(FakeLLM(), docs, 0.3, 3)
        assert strict == fresh

    def test_fit_and_predict(self, data):
        model = LLMTraversal(data.taxonomy, backend=FakeLLM(), progress=False).fit(dev=data.dev)
        assert set(model.settings) >= {
            "expand_threshold",
            "max_children",
            "score_power",
            "per_doc_norm",
            "prompts_per_doc",
        }
        report = shelver.evaluate(model, data.test)
        assert report.inconsistency == 0.0 and report.hf1 > 0

    def test_new_nodes_are_offered(self, data):
        backend = FakeLLM()
        model = LLMTraversal(data.taxonomy, backend=backend).fit(dev=data.dev)
        data.taxonomy.add_node("SPC", parent="SP", name="Cosmology")
        model.predict(["Cosmology and the physics of stars."])
        assert any("Cosmology" in p for p in backend.prompts[-3:])

    def test_models(self):
        assert shelver.LLMConfig().resolved_model()[2] == "qwen"
        assert shelver.LLMConfig(model="mistral").resolved_model()[0].startswith("RedHatAI/Mistral")
        assert shelver.LLMConfig(model="org/my-Mistral-model").resolved_model()[2] == "mistral"
        with pytest.raises(ConfigError):
            shelver.LLMConfig(backend="openai")


class TestRetrieval:
    def model(self, data, cls=LLMRetrievalTraversal):
        return cls(data.taxonomy, backend=FakeLLM(), encoder=FakeEncoder(), progress=False)

    def test_examples_and_descriptions(self, data):
        model = self.model(data).fit(data.train, dev=data.dev)
        assert len(model.descriptions) == 15 and model.descriptions["SMN"].startswith(
            "Documents about"
        )
        prompt = model.backend.prompts[-1]
        assert (
            prompt.startswith("Similar documents from the training data") and "Example 1:" in prompt
        )
        assert ": Documents about" in prompt  # options carry descriptions

    def test_snippets_are_seeded(self, data):
        model = self.model(data)
        assert model.snippets(data.train) == model.snippets(data.train)
        assert len(model.snippets(data.train)["S"]) == 3

    def test_save_and_load(self, data, tmp_path):
        model = self.model(data).fit(data.train, dev=data.dev)
        model.save(tmp_path / "rag")
        loaded = shelver.load(tmp_path / "rag")
        loaded._backend, loaded._encoder = FakeLLM(), FakeEncoder()
        assert loaded.descriptions == model.descriptions and loaded.train_ids == model.train_ids
        assert loaded.predict_scores(data.test) == model.predict_scores(data.test)


class TestAgent:
    def test_tool_loop(self, data):
        agent = LLMAgent(
            data.taxonomy, backend=FakeLLM(), encoder=FakeEncoder(), progress=False
        ).fit(data.train, dev=data.dev)
        scores = agent.predict_scores(["Telescopes and the physics of light."])[0]
        assert scores and set(scores.values()) == {1.0}
        assert data.taxonomy.is_closed(scores)

    def test_forced_final_answer(self, data):
        agent = LLMAgent(
            data.taxonomy, backend=FakeLLM(), encoder=FakeEncoder(), max_turns=0, descriptions=False
        )
        agent.fit(data.train, dev=data.dev)
        assert agent.predict_scores(["anything"])[0] == {"S": 1.0}

    def test_tools(self, data):
        agent = LLMAgent(data.taxonomy, backend=FakeLLM(), encoder=FakeEncoder())
        state = {"calls": {}, "invalid_ids": 0, "neighbours": [], "submitted": None}
        assert agent.tool(state, "get_children", {"node": "S"}).startswith(
            "Subcategories of S (Science)"
        )
        assert agent.tool(state, "get_node", {"node": "XX"}) == "Unknown category id: XX"
        assert agent.tool(state, "submit", {"labels": ["SM", "nope"]}) == "Submitted."
        assert state["submitted"] == ["SM"] and state["invalid_ids"] == 2

    def test_needs_qwen(self, taxonomy):
        with pytest.raises(ConfigError, match="Qwen"):
            LLMAgent(taxonomy, model="mistral")
