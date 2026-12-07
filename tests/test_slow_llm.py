"""CPU smoke test of the transformers backend: grammar-constrained answers of a tiny random model."""

import re

import pytest

import shelver
from shelver.methods.llm import prompts
from shelver.methods.llm.backends import TransformersBackend

pytestmark = pytest.mark.slow

TINY_LM = "hf-internal-testing/tiny-random-LlamaForCausalLM"
TEMPLATE = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}assistant:"


@pytest.fixture(scope="module")
def backend():
    pytest.importorskip("xgrammar")
    b = TransformersBackend(TINY_LM, family="llama", device="cpu")
    if not getattr(b.tokenizer, "chat_template", None):
        b.tokenizer.chat_template = TEMPLATE
    return b


def test_answers_follow_the_grammar(backend, taxonomy):
    messages, labels, none = prompts.build_messages(
        taxonomy, "Stars and galaxies.", "S", ["SM", "SP", "SB"]
    )
    regex = prompts.answer_regex(labels, none, 10)
    out = backend.generate([(messages, regex, prompts.max_answer_tokens(labels, 10))])[0]
    assert re.fullmatch(regex, out["text"]), out["text"]
    assert all(0.0 <= p <= 1.0 for p in out["token_probs"])


def test_walk_end_to_end(backend, data):
    model = shelver.LLMTraversal(data.taxonomy, backend=backend, doc_tokens=50, progress=False)
    model.fit(dev=data.dev[:3])
    assert shelver.evaluate(model, data.test[:2]).inconsistency == 0.0
