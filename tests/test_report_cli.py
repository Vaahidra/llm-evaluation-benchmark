import json
from pathlib import Path

import pytest

from llm_eval_bench.cli import main
from llm_eval_bench.providers import FakeProvider
from llm_eval_bench.report import render_markdown, to_dict, write_json, write_markdown
from llm_eval_bench.runner import run_benchmark


def test_json_and_markdown_outputs(tmp_path: Path, tiny_suite, grounded_suite) -> None:
    providers = [
        FakeProvider("oracle", responder=lambda r: "Paris"),
        FakeProvider("broken", responder=lambda r: (_ for _ in ()).throw(RuntimeError("x"))),
    ]
    result = run_benchmark([tiny_suite, grounded_suite], providers)
    data = to_dict(result, created_at="2026-01-01T00:00:00+00:00")
    assert data["created_at"] == "2026-01-01T00:00:00+00:00"
    assert data["leaderboard"][0]["provider"] == "fake:oracle"
    # NaN latencies of the all-error provider become null, so the JSON is strict.
    broken = next(s for s in data["leaderboard"] if s["provider"] == "fake:broken")
    assert broken["errors"] == 3

    json_path = write_json(result, tmp_path / "out" / "results.json")
    parsed = json.loads(json_path.read_text("utf-8"), parse_constant=pytest.fail)
    assert len(parsed["items"]) == 6

    markdown = render_markdown(result)
    assert markdown.startswith("# LLM Evaluation Leaderboard")
    assert "| 1 | `fake:oracle` |" in markdown
    assert "## Suite `tiny-grounded`" in markdown and "Halluc. rate" in markdown
    assert write_markdown(result, tmp_path / "lb.md").read_text("utf-8") == markdown


def test_cli_list_suites(capsys) -> None:
    assert main(["list-suites"]) == 0
    assert capsys.readouterr().out.split() == ["grounded-qa", "qa-basic"]


def test_cli_run_writes_results(tmp_path: Path, capsys) -> None:
    code = main(
        [
            "run",
            "--suite",
            "qa-basic",
            "--provider",
            "fake:oracle",
            "--provider",
            "fake:fast",
            "--judge",
            "reference",
            "--out",
            str(tmp_path),
        ]
    )
    assert code == 0
    assert (tmp_path / "results.json").is_file() and (tmp_path / "leaderboard.md").is_file()
    assert "| 1 | `fake:oracle` |" in capsys.readouterr().out


def test_cli_refuses_real_provider_with_default_budget(tmp_path: Path, capsys) -> None:
    code = main(["run", "--provider", "anthropic:any-model", "--out", str(tmp_path)])
    assert code == 2
    assert "Refused by cost guard" in capsys.readouterr().err
    assert not (tmp_path / "results.json").exists()


def test_cli_estimate(tmp_path: Path, capsys) -> None:
    pricing = tmp_path / "pricing.yaml"
    pricing.write_text(
        "models:\n  openai/m: {input_per_mtok: 1000, output_per_mtok: 1000}\n", "utf-8"
    )
    assert main(["estimate", "--provider", "fake:oracle"]) == 0
    assert "WITHIN BUDGET" in capsys.readouterr().out
    args = ["estimate", "--provider", "openai:m", "--pricing", str(pricing)]
    assert main(args) == 2
    assert "REFUSED" in capsys.readouterr().out
    assert main([*args, "--budget", "1000"]) == 0


def test_cli_reports_bad_input(capsys) -> None:
    assert main(["run", "--suite", "missing-suite"]) == 1
    assert "Error" in capsys.readouterr().err


def test_cli_run_with_concurrency_and_rate_limit_matches_sequential(tmp_path) -> None:
    from llm_eval_bench.cli import main

    base = ["run", "--provider", "fake:oracle", "--suite", "qa-basic"]
    assert main([*base, "--out", str(tmp_path / "seq")]) == 0
    assert (
        main([*base, "--concurrency", "4", "--rate-limit", "1000", "--out", str(tmp_path / "par")])
        == 0
    )
    import json

    seq = json.loads((tmp_path / "seq" / "results.json").read_text())
    par = json.loads((tmp_path / "par" / "results.json").read_text())
    assert seq["items"] == par["items"]


def test_cli_rejects_invalid_concurrency(tmp_path, capsys) -> None:
    from llm_eval_bench.cli import main

    code = main(["run", "--provider", "fake:oracle", "--concurrency", "0", "--out", str(tmp_path)])
    assert code == 1
    assert "concurrency" in capsys.readouterr().err
