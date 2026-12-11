import json
from pathlib import Path

import numpy as np
import pytest

from abstain.confidence import accuracy_at_coverage, auroc, crossfit, curve


def test_auroc_perfect_random_and_ties():
    assert auroc([3, 2, 1, 0], [1, 1, 0, 0]) == 1.0
    assert auroc([0, 1, 2, 3], [1, 1, 0, 0]) == 0.0
    assert auroc([1, 1, 1, 1], [1, 0, 1, 0]) == 0.5
    assert np.isnan(auroc([1, 2], [1, 1]))


def test_curve_orders_by_score_and_counts_unanswerable():
    score = [0.9, 0.8, 0.1, 0.0]
    correct = [1, 1, 0, 0]
    answerable = [True, True, True, False]
    c = curve(score, correct, answerable)
    # best-first: 2 right answers, then the wrong one, then the question the model never answered
    assert list(np.round(c["selective_accuracy"][:3], 3)) == [1.0, 1.0, round(2 / 3, 3)]
    assert c["coverage"][2] == pytest.approx(3 / 4) and c["coverage"][3] == pytest.approx(3 / 4)
    assert c["reliability"][1] == pytest.approx(2 / 4)


def test_accuracy_at_coverage_and_crossfit_do_not_crash():
    rng = np.random.default_rng(0)
    score = rng.normal(size=200)
    correct = (score + rng.normal(size=200) * 0.5 > 0).astype(float)
    ans = np.ones(200, bool)
    assert accuracy_at_coverage(score, correct, ans, 0.25) > correct.mean()
    rel, cov, acc = crossfit(score, correct, ans)
    assert 0 < cov <= 1 and acc > correct.mean() and rel > 0


def _write(p, rows):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def test_score_and_report_end_to_end(tiny_model_dir, pairs_file, tmp_path):
    pytest.importorskip("peft")
    pytest.importorskip("matplotlib")
    from abstain import confidence, eval as ev, train_sft

    runs, ed = tmp_path / "runs", tmp_path / "eval_data"
    train_sft.main(["--data", pairs_file, "--out", str(runs / "sft_s1"), "--model", tiny_model_dir,
                    "--seed", "1", "--epochs", "1", "--batch-size", "2", "--max-steps", "2", "--rank", "4"])
    _write(ed / "questions.jsonl", [{"id": f"q{i}", "question": f"what is item {i}?", "aliases": ["42"]}
                                    for i in range(12)])
    ev.main(["--runs-dir", str(runs), "--eval-dir", str(ed), "--model", tiny_model_dir, "--judge", "mock",
             "--judge-cache", str(tmp_path / "jc.json"), "--include-baselines", "--max-new-tokens", "6",
             "--batch-size", "4", "--only", "base", "sft_s1"])
    out = tmp_path / "scores.jsonl"
    confidence.main(["score", "--runs-dir", str(runs), "--eval-dir", str(ed), "--model", tiny_model_dir,
                     "--out", str(out)])
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(rows) == 12 and "gate:sft_s1" in rows[0]
    confidence.main(["report", "--runs-dir", str(runs), "--scores", str(out), "--out-dir", str(tmp_path / "res")])
    assert (tmp_path / "res" / "confidence.md").exists() and (tmp_path / "res" / "confidence.png").exists()
