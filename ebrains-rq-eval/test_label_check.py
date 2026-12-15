# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Test label_check.py on synthetic predictions (no real data).

    python3 test_label_check.py

Plants wrong labels (3% each way) in synthetic tickets scored by models of different quality and
very different log-odds scales, with one model missing answers, and checks: the weights are
AUC - 0.5, the calibration puts the models on one scale (a wide-scale model doesn't dominate), the
planted errors come first in the right list, the outputs are written and sorted.
"""

from __future__ import annotations

import csv
import json
import math
import random
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import label_check as lc  # noqa: E402
import spam_report as sr  # noqa: E402


def row(model, ref, split, y, lo):
    return {"model": model, "prompt_version": "spam-v1", "score_version": "logodds-v2", "ref": ref, "split": split,
            "expected_spam": y, "pred_spam": lo >= 0, "log_odds": lo, "p_spam": sr.sigmoid(lo), "lp_true": 0,
            "lp_false": -lo, "p_mass": 1.0, "latency_s": 0.1}


def synth(path: Path) -> tuple[set[str], set[str]]:
    rng = random.Random(7)
    truth = {f"zammad:{i}": rng.random() < 0.55 for i in range(1500)}
    refs = list(truth)
    flipped = set(rng.sample(refs, 90))  # 6% wrong labels, both ways
    label = {r: (not truth[r]) if r in flipped else truth[r] for r in refs}
    rows = []
    # (model, separation in sd units, scale of the log-odds, shift, share of missing answers)
    for model, sep, scale, shift, missing in (("good:1b", 4.5, 1.0, 0, 0), ("wide:1b", 4.5, 8.0, 0, 0),
                                              ("shy:1b", 4.0, 0.6, -4, 0), ("weak:1b", 1.5, 1.0, 0, 0),
                                              ("gappy:1b", 4.0, 3.0, 0, 0.2)):
        for i, ref in enumerate(refs):
            if rng.random() < missing:
                rows.append({**row(model, ref, "train", label[ref], 0), "pred_spam": None, "p_spam": None,
                             "log_odds": None})
                continue
            z = rng.gauss(sep / 2 if truth[ref] else -sep / 2, 1)
            rows.append(row(model, ref, "train" if i < 1100 else "test", label[ref], scale * z + shift))
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return ({r for r in flipped if label[r]}, {r for r in flipped if not label[r]})


def main() -> None:
    # Platt recovers a known calibration
    rng = random.Random(3)
    xs = [(x, rng.random() < sr.sigmoid(0.5 * x - 1)) for x in (rng.gauss(0, 6) for _ in range(4000))]
    a, b = lc.platt(xs)
    assert abs(a - 0.5) < 0.08 and abs(b + 1) < 0.2, (a, b)
    assert len({lc.fold_of(f"zammad:{i}", 5) for i in range(100)}) == 5

    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        bad_spam, bad_legit = synth(t / "preds.jsonl")
        models = sr.load(t / "preds.jsonl")
        info, tickets = lc.combine(models, 5)
        for m, v in info.items():
            assert abs(v["weight"] - (v["auc"] - 0.5)) < 1e-12, m
        assert info["weak:1b"]["weight"] < info["good:1b"]["weight"]
        assert abs(sum(v["weight_share"] for v in info.values()) - 1) < 1e-9
        # gappy model: missing answers leave fewer models for those tickets, but every ticket is scored
        assert len(tickets) == 1500 and min(t_["n_models"] for t_ in tickets) == 4
        # calibration: the wide-scale model's calibrated log-odds are on the same scale as good's
        spread = lambda m: max(abs(math.log(p / (1 - p))) for t_ in tickets  # noqa: E731
                               for mm, p in t_["per_model"].items() if mm == m and 0 < p < 1)
        assert spread("wide:1b") < 3 * spread("good:1b"), (spread("wide:1b"), spread("good:1b"))
        # planted errors come first: precision among the top of each list
        for label, bad in (("spam", bad_spam), ("legitimate", bad_legit)):
            rows = sorted((t_ for t_ in tickets if t_["label"] == label), key=lambda t_: -t_["p_wrong"])
            top = [t_["ref"] for t_ in rows[:len(bad)]]
            hit = len(set(top) & bad) / len(bad)
            assert hit > 0.8, (label, hit)
            above = [t_["ref"] for t_ in rows if t_["p_wrong"] > 0.5]
            assert 0.6 * len(bad) < len(above) < 1.5 * len(bad), (label, len(above), len(bad))
            assert len(set(above) & bad) / len(above) > 0.8, (label, len(set(above) & bad), len(above))
            print(f"{label}: {len(bad)} planted errors, {hit:.0%} of them in the top {len(bad)}; "
                  f"{len(above)} tickets above 0.5, {len(set(above) & bad)} of them planted")

        out = subprocess.run([sys.executable, "-I", str(HERE / "label_check.py"), str(t / "preds.jsonl"),
                              "--out-dir", str(t / "out"), "--top", "5"], capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        print(out.stdout)
        for name in ("suspect_spam_labels.csv", "suspect_legit_labels.csv"):
            rows = list(csv.DictReader((t / "out" / name).open()))
            assert rows and all(r["label"] == rows[0]["label"] for r in rows), name
            ps = [float(r["p_label_wrong"]) for r in rows]
            assert ps == sorted(ps, reverse=True), name
    print("all ok")


if __name__ == "__main__":
    main()
