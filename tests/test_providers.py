from types import SimpleNamespace

import pytest

from llm_eval_bench.providers import (
    FAKE_PRESETS,
    FakeProvider,
    ModelProvider,
    ProviderRequest,
    create_provider,
    estimate_tokens,
)
from llm_eval_bench.providers.anthropic import AnthropicProvider
from llm_eval_bench.providers.ollama import OllamaProvider
from llm_eval_bench.providers.openai_compat import OpenAICompatibleProvider


def _req(task_id: str = "t1", prompt: str = "Q: Capital of France?") -> ProviderRequest:
    return ProviderRequest(prompt=prompt, metadata={"task_id": task_id})


def test_fake_provider_is_deterministic_and_simulates_usage() -> None:
    a = FakeProvider.from_preset("balanced", answers={"t1": "Paris"})
    b = FakeProvider.from_preset("balanced", answers={"t1": "Paris"})
    first, second = a.complete(_req()), b.complete(_req())
    assert first == second
    assert first.latency_ms is not None and first.latency_ms > 0
    assert first.input_tokens == estimate_tokens("Q: Capital of France?")
    assert first.output_tokens >= 1
    assert isinstance(a, ModelProvider)
    assert a.name == "fake:balanced" and a.pricing_key == "fake/balanced"
    assert not a.billable


def test_oracle_always_answers_from_the_key() -> None:
    answers = {f"t{i}": f"answer {i}" for i in range(50)}
    oracle = FakeProvider.from_preset("oracle", answers=answers)
    assert all(oracle.complete(_req(k)).text == v for k, v in answers.items())


def test_accuracy_profile_shapes_the_error_rate() -> None:
    answers = {f"t{i}": f"answer {i}" for i in range(400)}
    fast = FakeProvider.from_preset("fast", answers=answers)
    correct = sum(fast.complete(_req(k)).text == v for k, v in answers.items())
    assert abs(correct / 400 - FAKE_PRESETS["fast"].accuracy) < 0.08


def test_custom_responder_and_max_tokens_cap() -> None:
    fake = FakeProvider("echo", responder=lambda r: "word " * 400)
    completion = fake.complete(ProviderRequest(prompt="x", max_tokens=16))
    assert completion.output_tokens == 16
    assert len(fake.calls) == 1


def test_unknown_preset_and_bad_specs() -> None:
    with pytest.raises(ValueError, match="Unknown fake preset"):
        FakeProvider.from_preset("nope")
    with pytest.raises(ValueError, match="kind:model"):
        create_provider("fake")
    with pytest.raises(ValueError, match="Unknown provider kind"):
        create_provider("mystery:model")


def test_factory_builds_real_adapters_without_calling_them() -> None:
    anthropic = create_provider("anthropic:some-model")
    openai = create_provider("openai:some-model", base_url="http://localhost:8000/v1")
    ollama = create_provider("ollama:llama3")
    assert anthropic.billable and anthropic.pricing_key == "anthropic/some-model"
    assert openai.billable and openai.pricing_key == "openai/some-model"
    assert not ollama.billable and ollama.pricing_key == "ollama/llama3"


def test_anthropic_adapter_parses_a_stubbed_response() -> None:
    captured = {}

    def create(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="Paris")],
            usage=SimpleNamespace(input_tokens=12, output_tokens=2),
        )

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    provider = AnthropicProvider("m", client=client)
    out = provider.complete(ProviderRequest(prompt="Q", system="be brief", max_tokens=8))
    assert (out.text, out.input_tokens, out.output_tokens) == ("Paris", 12, 2)
    assert out.latency_ms is None
    assert captured["system"] == "be brief" and captured["max_tokens"] == 8


def test_openai_adapter_parses_a_stubbed_response() -> None:
    captured = {}

    def create(**kwargs):
        captured.update(kwargs)
        message = SimpleNamespace(content="Tokyo")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)],
            usage=SimpleNamespace(prompt_tokens=9, completion_tokens=1),
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    provider = OpenAICompatibleProvider("m", client=client)
    out = provider.complete(ProviderRequest(prompt="Q", system="sys"))
    assert (out.text, out.input_tokens, out.output_tokens) == ("Tokyo", 9, 1)
    assert [m["role"] for m in captured["messages"]] == ["system", "user"]


def test_openai_adapter_requires_api_key_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MY_KEY", raising=False)
    provider = OpenAICompatibleProvider("m", api_key_env="MY_KEY")
    with pytest.raises(RuntimeError, match="MY_KEY"):
        provider.complete(ProviderRequest(prompt="Q"))


def test_ollama_adapter_uses_injected_transport() -> None:
    seen = {}

    def transport(url, payload, timeout):
        seen.update(url=url, payload=payload)
        return {"message": {"content": "Mercury"}, "prompt_eval_count": 7, "eval_count": 3}

    provider = OllamaProvider("llama3", host="http://box:11434/", transport=transport)
    out = provider.complete(ProviderRequest(prompt="Q", max_tokens=5))
    assert (out.text, out.input_tokens, out.output_tokens) == ("Mercury", 7, 3)
    assert seen["url"] == "http://box:11434/api/chat"
    assert seen["payload"]["stream"] is False
    assert seen["payload"]["options"]["num_predict"] == 5


def test_ollama_rejects_non_http_hosts() -> None:
    with pytest.raises(ValueError, match="http"):
        OllamaProvider("m", host="file:///etc/passwd")
