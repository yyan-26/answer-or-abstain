"""CPU end-to-end smoke test on a random tiny model: SFT -> DPO (both refs) -> eval -> analyze."""
import json
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("peft")


def _write(p, rows):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_pipeline(tiny_model_dir, pairs_file, tmp_path):
    from abstain import analyze, eval as ev, train_dpo, train_sft
    from abstain.common import read_json

    runs = tmp_path / "runs"
    train_sft.main(["--data", pairs_file, "--out", str(runs / "sft_s1"), "--model", tiny_model_dir,
                    "--seed", "1", "--epochs", "1", "--batch-size", "2", "--max-steps", "2", "--rank", "4"])
    assert (runs / "sft_s1" / "adapter").exists()
    for ref in ("base", "sft"):
        train_dpo.main(["--data", pairs_file, "--out", str(runs / f"dpo_{ref}_s1"), "--model", tiny_model_dir,
                        "--sft-ckpt", str(runs / "sft_s1" / "adapter"), "--ref", ref, "--beta", "0.1", "--seed", "1",
                        "--batch-size", "2", "--max-steps", "2"])
        cfg = read_json(runs / f"dpo_{ref}_s1" / "config.json")
        assert cfg["kind"] == "dpo" and cfg["ref"] == ref

    ed = tmp_path / "eval_data"
    _write(ed / "questions.jsonl", [{"id": f"q{i}", "question": f"what is item {i}?", "aliases": ["42"]}
                                    for i in range(4)])
    _write(ed / "fake.jsonl", [{"id": f"f{i}", "question": f"who wrote Zorvak {i}?"} for i in range(4)])
    _write(ed / "mmlu.jsonl", [{"id": f"m{i}", "question": "q?", "choices": ["a", "b", "c", "d"], "answer": 0}
                               for i in range(4)])
    ev.main(["--runs-dir", str(runs), "--eval-dir", str(ed), "--model", tiny_model_dir, "--judge", "mock",
             "--judge-cache", str(tmp_path / "jc.json"), "--include-baselines", "--max-new-tokens", "6",
             "--batch-size", "4"])
    for d in runs.iterdir():
        assert (d / "eval.jsonl").exists(), d
    analyze.main(["--runs-dir", str(runs), "--out-dir", str(tmp_path / "res")])
    assert (tmp_path / "res" / "summary.md").exists() and (tmp_path / "res" / "summary.png").exists()


def test_build_pairs_runs_and_output_loads(tiny_model_dir, tmp_path):
    from abstain import build_pairs
    from abstain.data import load_pairs

    qf = tmp_path / "q.jsonl"
    _write(qf, [{"id": f"q{i}", "question": f"what is item {i}?", "aliases": ["zzz"]} for i in range(6)])
    out = tmp_path / "pairs.jsonl"
    build_pairs.main(["--questions", str(qf), "--out", str(out), "--model", tiny_model_dir,
                      "--max-new-tokens", "6", "--batch-size", "3"])
    assert out.exists() and out.with_suffix(".stats.json").exists()
    load_pairs(str(out))  # schema validation (may be empty for a random model)
