from pathlib import Path

import pytest

from llm_eval_bench.tasks import (
    SuiteError,
    list_bundled_suites,
    load_bundled_suite,
    load_suite,
    parse_suite,
    resolve_suite,
)


def _suite(**overrides):
    data = {
        "name": "s",
        "prompt_template": "Q: {question}",
        "tasks": [{"id": "a", "question": "q?", "answers": ["x"]}],
    }
    data.update(overrides)
    return data


def test_bundled_suites_load_and_are_valid() -> None:
    assert list_bundled_suites() == ["grounded-qa", "qa-basic"]
    qa = load_bundled_suite("qa-basic")
    grounded = load_bundled_suite("grounded-qa")
    assert len(qa.tasks) == 10 and not qa.grounded
    assert len(grounded.tasks) == 8 and grounded.grounded
    assert all(t.context for t in grounded.tasks)


def test_render_uses_template() -> None:
    suite = load_bundled_suite("grounded-qa")
    prompt = suite.render(suite.tasks[0])
    assert "Aino Virtanen" in prompt and "Who founded" in prompt


def test_answers_accept_a_single_string() -> None:
    suite = parse_suite(_suite(tasks=[{"id": "a", "question": "q", "answers": "x"}]))
    assert suite.tasks[0].answers == ("x",)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"name": ""}, "'name' is required"),
        ({"prompt_template": "no placeholder"}, "must contain {question}"),
        ({"prompt_template": "{question} {secret}"}, "unknown template fields"),
        ({"prompt_template": "{question"}, "Invalid prompt_template"),
        ({"tasks": []}, "non-empty list"),
        ({"tasks": [{"id": "a", "question": "q", "answers": []}]}, "non-empty"),
        (
            {
                "tasks": [
                    {"id": "a", "question": "q", "answers": ["x"]},
                    {"id": "a", "question": "q2", "answers": ["y"]},
                ]
            },
            "duplicate id",
        ),
        ({"prompt_template": "{context} {question}"}, "some tasks have no context"),
    ],
)
def test_invalid_suites_are_rejected(overrides: dict, message: str) -> None:
    with pytest.raises(SuiteError, match=message):
        parse_suite(_suite(**overrides))


def test_load_suite_from_file_and_resolve(tmp_path: Path) -> None:
    path = tmp_path / "custom.yaml"
    path.write_text(
        "name: custom\nprompt_template: 'Q: {question}'\n"
        "tasks:\n  - {id: c1, question: 'Why?', answers: [because]}\n",
        encoding="utf-8",
    )
    assert load_suite(path).name == "custom"
    assert resolve_suite(str(path)).tasks[0].id == "c1"
    assert resolve_suite("qa-basic").name == "qa-basic"
    with pytest.raises(SuiteError):
        resolve_suite("does-not-exist")
    with pytest.raises(SuiteError):
        load_bundled_suite("nope")
