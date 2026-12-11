"""Task suites defined in YAML.

Schema::

    name: qa-basic                # unique suite name
    description: ...
    version: 1
    system: optional system prompt
    prompt_template: |            # may use {question} and {context}
      Question: {question}
      Answer:
    tasks:
      - id: qa-001                # unique within the suite
        question: ...
        answers: [Paris]          # one or more accepted references
        context: optional grounding passage
"""

from __future__ import annotations

import string
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

_ALLOWED_FIELDS = {"question", "context"}


class SuiteError(ValueError):
    """Raised when a suite file is malformed."""


@dataclass(frozen=True)
class Task:
    id: str
    question: str
    answers: tuple[str, ...]
    context: str | None = None
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class TaskSuite:
    name: str
    prompt_template: str
    tasks: tuple[Task, ...]
    description: str = ""
    version: int = 1
    system: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def render(self, task: Task) -> str:
        return self.prompt_template.format(question=task.question, context=task.context or "")

    @property
    def grounded(self) -> bool:
        return any(task.context for task in self.tasks)


def _template_fields(template: str) -> set[str]:
    try:
        return {name for _, name, _, _ in string.Formatter().parse(template) if name is not None}
    except ValueError as exc:
        raise SuiteError(f"Invalid prompt_template: {exc}") from exc


def _as_str_tuple(value: Any, where: str) -> tuple[str, ...]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not value:
        raise SuiteError(f"{where}: expected a non-empty string or list of strings")
    out = tuple(str(v).strip() for v in value)
    if any(not v for v in out):
        raise SuiteError(f"{where}: empty answer")
    return out


def parse_suite(data: Any, source: str = "<memory>") -> TaskSuite:
    """Validate a parsed YAML document and build a :class:`TaskSuite`."""
    if not isinstance(data, dict):
        raise SuiteError(f"{source}: top level must be a mapping")
    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        raise SuiteError(f"{source}: 'name' is required")
    template = data.get("prompt_template")
    if not isinstance(template, str) or not template.strip():
        raise SuiteError(f"{source}: 'prompt_template' is required")
    unknown = _template_fields(template) - _ALLOWED_FIELDS
    if unknown:
        raise SuiteError(f"{source}: unknown template fields {sorted(unknown)}")
    if "question" not in _template_fields(template):
        raise SuiteError(f"{source}: prompt_template must contain {{question}}")
    raw_tasks = data.get("tasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise SuiteError(f"{source}: 'tasks' must be a non-empty list")

    tasks: list[Task] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_tasks):
        where = f"{source}: tasks[{index}]"
        if not isinstance(raw, dict):
            raise SuiteError(f"{where}: must be a mapping")
        task_id = str(raw.get("id", "")).strip()
        if not task_id:
            raise SuiteError(f"{where}: 'id' is required")
        if task_id in seen:
            raise SuiteError(f"{where}: duplicate id {task_id!r}")
        seen.add(task_id)
        question = str(raw.get("question", "")).strip()
        if not question:
            raise SuiteError(f"{where}: 'question' is required")
        context = raw.get("context")
        if context is not None:
            context = str(context).strip() or None
        tags = tuple(str(t) for t in raw.get("tags", []) or [])
        tasks.append(
            Task(
                id=task_id,
                question=question,
                answers=_as_str_tuple(raw.get("answers"), where + ".answers"),
                context=context,
                tags=tags,
            )
        )

    if "context" in _template_fields(template) and any(t.context is None for t in tasks):
        raise SuiteError(f"{source}: template uses {{context}} but some tasks have no context")

    system = data.get("system")
    return TaskSuite(
        name=name.strip(),
        description=str(data.get("description", "")).strip(),
        version=int(data.get("version", 1)),
        system=str(system).strip() if system else None,
        prompt_template=template,
        tasks=tuple(tasks),
    )


def load_suite(path: str | Path) -> TaskSuite:
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        return parse_suite(yaml.safe_load(fh), source=str(path))


def list_bundled_suites() -> list[str]:
    root = resources.files("llm_eval_bench.suites")
    return sorted(p.name[: -len(".yaml")] for p in root.iterdir() if p.name.endswith(".yaml"))


def load_bundled_suite(name: str) -> TaskSuite:
    if name not in list_bundled_suites():
        raise SuiteError(f"Unknown bundled suite {name!r}; available: {list_bundled_suites()}")
    resource = resources.files("llm_eval_bench.suites") / f"{name}.yaml"
    return parse_suite(yaml.safe_load(resource.read_text(encoding="utf-8")), source=name)


def resolve_suite(name_or_path: str) -> TaskSuite:
    """Load a bundled suite by name, or a suite file by path."""
    if name_or_path in list_bundled_suites():
        return load_bundled_suite(name_or_path)
    path = Path(name_or_path)
    if path.is_file():
        return load_suite(path)
    raise SuiteError(f"{name_or_path!r} is neither a bundled suite nor an existing file")
