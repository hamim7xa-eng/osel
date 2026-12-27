"""Messages that new users ran into: each one must say what to do next."""

from __future__ import annotations

import json
import shlex

import pytest

import osel
from osel.cli import main
from osel.compare import compare_runs
from osel.errors import IncompatibleRunsError
from osel.repeated import compare_repeated


def _write(path, ids, score="score"):
    path.write_text("".join(json.dumps({"id": i, score: n % 2}) + "\n" for n, i in enumerate(ids)), "utf-8")
    return str(path)


def _import(tmp_path, ids, name):
    out = str(tmp_path / f"{name}.run.json")
    source = _write(tmp_path / f"{name}.jsonl", ids)
    assert main(["--store", str(tmp_path / "s"), "import", "scores", source, "--name", name, "-o", out]) == 0
    return out


@pytest.mark.parametrize(
    ("args", "advice"),
    [
        (["--gap", "5", "--disagreement", "0.15"], "write 0.05 for 5%"),
        (["--gap", "0.05", "--disagreement", "15"], "write 0.15 for 15%"),
    ],
)
def test_power_explains_a_rate_in_percent(args, advice, capsys) -> None:
    assert main(["power", *args]) == 2
    assert advice in capsys.readouterr().err


def test_power_gives_no_percent_advice_for_a_fraction(capsys) -> None:
    assert main(["power", "--gap", "0.2", "--disagreement", "0.15"]) == 2
    assert "%" not in capsys.readouterr().err


def test_different_questions_are_counted_and_named(tmp_path, capsys) -> None:
    old = _import(tmp_path, ["a", "b", "c"], "old")
    new = _import(tmp_path, ["b", "c", "d\x1b[2J", "e", "f", "g"], "new")
    capsys.readouterr()
    assert main(["compare", old, new]) == 2
    err = capsys.readouterr().err
    assert "dataset changed: 2 ids are in both runs (the baseline has 3, the current run 6)" in err
    assert "only in the baseline: 'a';" in err
    assert "only in the current run: 'd\\x1b[2J', 'e', 'f' and 1 more" in err
    assert "sha256" not in err and "\x1b" not in err


def _evaluate(question):
    rows = [{"id": f"q{i}", "input": f"{question} {i}", "reference": "a"} for i in range(6)]
    return osel.evaluate(rows, predictions={r["id"]: "a" for r in rows}, metrics=["exact_match"], name="t")


def test_same_ids_with_other_content() -> None:
    with pytest.raises(IncompatibleRunsError) as info:
        compare_runs(_evaluate("old"), _evaluate("new"))
    assert info.value.details == [
        "dataset changed: both runs have the same 6 ids, but the data behind them differs"
    ]


def test_a_run_name_is_explained(tmp_path, capsys) -> None:
    store = ["--store", str(tmp_path / "s")]
    source = _write(tmp_path / "x.jsonl", ["a", "b"])
    assert main([*store, "import", "scores", source, "--name", "mine"]) == 0
    capsys.readouterr()
    assert main([*store, "compare", "mine", "mine"]) == 2
    err = capsys.readouterr().err
    (stored,) = (tmp_path / "s").glob("*.json")
    assert "'mine' is a run name" in err and stored.stem in err
    assert main([*store, "compare", "other", "mine"]) == 2
    assert "no run file or stored run matches 'other'" in capsys.readouterr().err


def test_import_hint_works_with_a_store_that_starts_with_a_dash(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    source = _write(tmp_path / "x.jsonl", ["a", "b"])
    assert main(["--store=-st", "import", "scores", source]) == 0
    out = capsys.readouterr().out
    assert "in place of OLD.json or NEW.json" in out
    command = next(line for line in out.splitlines() if "if this is the new run" in line).split(":", 1)[1]
    args = shlex.split(command)[1:]
    assert "--store=-st" in args
    stored = next((tmp_path / "-st").glob("*.json"))
    assert main([str(stored) if a == "OLD.json" else a for a in args]) == 0


def test_a_one_line_summary_with_its_own_rows_is_refused(tmp_path, capsys) -> None:
    path = tmp_path / "s.jsonl"
    rows = [{"id": "a", "score": 1}, {"id": "b", "score": 0}]
    path.write_text(json.dumps({"id": "all", "score": 0.5, "rows": rows}), "utf-8")
    store = ["--store", str(tmp_path / "s")]
    assert main([*store, "import", "scores", str(path)]) == 2
    err = capsys.readouterr().err
    assert "'rows'" in err and "--rows" in err
    chat = {"id": "a", "score": 1, "messages": [{"role": "user", "content": "hi"}]}
    path.write_text(json.dumps(chat), "utf-8")
    assert main([*store, "import", "scores", str(path)]) == 0


@pytest.mark.parametrize(
    ("column", "noted"),
    [
        ("token_f1", False), ("on_time", False), ("error_free", False),
        ("runtime", True), ("durationMs", True), ("time_on_task", True), ("tokens", True),
    ],
)
def test_lower_is_better_note_reads_the_whole_name(tmp_path, capsys, column, noted) -> None:
    source = _write(tmp_path / "x.jsonl", ["a", "b"], column)
    assert main(["--store", str(tmp_path / "s"), "import", "scores", source, "--score", column]) == 0
    assert ("suggests that lower is better" in capsys.readouterr().out) is noted


def test_compare_repeats_the_row_number_note(tmp_path, capsys) -> None:
    numbered = [_import(tmp_path, ["1", "2", "3"], n) for n in ("old", "new")]
    named = [_import(tmp_path, ["a", "b", "c"], n) for n in ("old2", "new2")]
    capsys.readouterr()
    assert main(["compare", *numbered]) == 0
    assert capsys.readouterr().out.count("the ids are just row numbers") == 1
    assert main(["compare", *named]) == 0
    assert "row numbers" not in capsys.readouterr().out


def test_a_failure_only_in_a_later_baseline_run_is_reported() -> None:
    runs = [_evaluate("same") for _ in range(3)]
    del runs[1].examples[0]["scores"]["exact_match"]
    res = compare_repeated(runs[:2], runs[2:])
    assert res.metrics[0].n == 5
    assert any("1 example(s) were not scored in every run" in w for w in res.warnings)
