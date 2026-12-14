# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Test spam_report.py on synthetic predictions (no real data).

    python3 test_spam_report.py

Checks the statistics against brute force (AUC by counting pairs, AP by definition, the DeLong
interval against a bootstrap), the triage thresholds on hand-made scores and set on train and
checked on test, the p_mass check
(renormalised, close to 1, low with the other tokens named, inconsistent rows), the version filter,
that saturated probabilities are still ranked by their log-odds, and that the CSV and HTML outputs
are written and well formed.
"""

from __future__ import annotations

import csv
import json
import math
import random
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spam_report as sr  # noqa: E402


def row(model: str, ref: str, split: str, y: bool, lo: float, mass: float = 1.0, other: str = "null", **kw) -> dict:
    """A logodds-v2 prediction whose fields agree with each other."""
    p = 1 / (1 + math.exp(-lo)) if lo > -700 else 0.0
    lt = math.log(mass) - math.log1p(math.exp(-lo)) if lo > -30 else math.log(mass) - (-lo)
    lf = lt - lo
    alts = [["true", lt], ["false", lf]] + ([[other, math.log(1 - mass)]] if mass < 1 else [])
    return {"model": model, "prompt_version": "spam-v1", "score_version": "logodds-v2", "ref": ref, "split": split,
            "expected_spam": y, "pred_spam": lo >= 0, "lp_true": lt, "lp_false": lf, "log_odds": lo, "p_spam": p,
            "p_mass": math.exp(lt) + math.exp(lf), "bounded": None, "answer_token": "true" if lo >= 0 else "false",
            "answer_positions": 1, "n_alternatives": len(alts), "alternatives": [alts], "latency_s": 0.1, **kw}


def synth(path: Path) -> None:
    rng = random.Random(5)
    rows = []
    tickets = [(f"zammad:{i}", "train" if i < 700 else "test", rng.random() < 0.55) for i in range(1000)]
    # (model, separation, shift, mass): shy = scores shifted down, like qwen3:4b; lowmass = p_mass ~0.7
    for model, sep, shift, mass in (("good:1b", 5.0, 0, 1.0), ("weak:1b", 1.6, 0, None), ("shy:1b", 5.0, -6, None),
                                    ("lowmass:1b", 4.0, 0, 0.7), ("llama3.1:8b", 4.0, 0, None)):
        for ref, split, y in tickets:
            lo = rng.gauss(sep / 2 if y else -sep / 2, 2) + shift
            m = mass if mass is not None else 1 - abs(rng.gauss(0, 0.002))
            rows.append(row(model, ref, split, y, lo, m))
    # saturated: every P(spam) rounds to 1.0, but the log-odds still rank spam above legitimate tickets
    for ref, split, y in tickets:
        rows.append(row("saturated:1b", ref, split, y, rng.gauss(45 if y else 38, 2)))
    # an earlier, superseded prediction for one ticket: the latest must win
    rows.insert(0, {**rows[0], "log_odds": 99.0})
    # a later row of an older score version: ignored by default
    rows.append({**rows[2], "score_version": "logodds-v1", "log_odds": -99.0})
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def brute_auc(data) -> float:
    pos = [p for p, y, _ in data if y]
    neg = [p for p, y, _ in data if not y]
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


def check_triage() -> None:
    d = [(5, True, "s5"), (6, True, "s6"), (7, True, "s7"), (8, True, "s8"), (-1, True, "s-1"),
         (-5, False, "l-5"), (-4, False, "l-4"), (0, False, "l0"), (2, False, "l2")]
    t = sr.triage(d)
    assert (t["t_spam"], t["t_legit"]) == (2, -1), t
    assert (t["spam_auto"], t["spam_fp"], t["legit_auto"], t["legit_fn"], t["human"]) == (4, 0, 2, 0, 3), t
    assert (t["t_spam_ref"], t["t_legit_ref"]) == ("l2", "s-1") and not t["separated"], t
    assert abs(t["fp_rate_upper95"] - sr.upper95(0, 4)) < 1e-12
    # one error allowed on each side: the zones would overlap, so one cut at 0 decides everything
    t = sr.triage(d, allow=1)
    assert (t["spam_auto"], t["spam_fp"], t["legit_auto"], t["legit_fn"], t["human"]) == (4, 1, 3, 1, 0), t
    assert t["separated"]
    # perfectly separated: nothing left for humans, no errors
    t = sr.triage([(3, True, "a"), (4, True, "b"), (-2, False, "c"), (1, False, "d")])
    assert t["separated"] and (t["spam_auto"], t["legit_auto"], t["human"], t["spam_fp"], t["legit_fn"]) == (2, 2, 0, 0, 0)
    # a spam ticket tied with the highest legitimate one stays with humans
    t = sr.triage([(2, True, "a"), (4, True, "b"), (-2, False, "c"), (2, False, "d")])
    assert (t["spam_auto"], t["legit_auto"], t["human"], t["ties_at_t_spam"]) == (1, 1, 2, 1), t


def check_apply() -> None:
    # thresholds from one set applied to another: errors are counted, not prevented
    d = [(9, True, "a"), (3, False, "b"), (1, True, "c"), (-6, True, "d"), (-7, False, "e"), (0, False, "f")]
    c = sr.apply_triage(d, t_spam=2, t_legit=-1)
    assert (c["spam_auto"], c["spam_fp"], c["legit_auto"], c["legit_fn"], c["human"], c["human_spam"]) == (1, 1, 1, 1, 2, 1), c
    assert c["fp_rate"] == 1 / 3 and c["fn_rate"] == 1 / 3 and abs(c["fp_rate_upper95"] - sr.upper95(1, 3)) < 1e-12, c
    # separated thresholds (t_legit > t_spam): one cut at t_spam
    c = sr.apply_triage(d, t_spam=2, t_legit=5)
    assert (c["spam_auto"], c["spam_fp"], c["legit_auto"], c["legit_fn"], c["human"]) == (1, 1, 2, 2, 0), c


def check_mass(models) -> None:
    good = sr.mass_check(models["good:1b"])
    assert good["exactly_1"] == good["n"] and good["verdict"].startswith("exactly 1"), good
    llama = sr.mass_check(models["llama3.1:8b"])
    assert llama["verdict"].startswith("close to 1") and llama["inconsistent"] == 0, llama
    low = sr.mass_check(models["lowmass:1b"])
    assert low["verdict"].startswith("LOW") and low["below_0_9"] == low["n"], low
    assert low["other_tokens"][0][0] == "null" and abs(low["other_tokens"][0][1] - 0.3) < 1e-6, low["other_tokens"]
    bad = dict(models["llama3.1:8b"])
    k = next(iter(bad))
    bad[k] = {**bad[k], "log_odds": bad[k]["log_odds"] + 1}
    assert sr.mass_check(bad)["inconsistent"] == 1 and sr.mass_check(bad)["verdict"].startswith("INCONSISTENT")
    assert sr.mass_check({"x": {"p_mass": None}})["verdict"].startswith("not recorded")
    # float32 rounding: a log-probability just above 0 is harmless
    r0 = next(iter(models["good:1b"].values()))
    ok = {**r0, "lp_true": 2e-7, "lp_false": -30.0, "log_odds": 30.0000002, "p_spam": sr.sigmoid(30.0000002),
          "p_mass": math.exp(2e-7) + math.exp(-30.0)}
    k = sr.mass_check({"a": ok})
    assert k["inconsistent"] == 0 and k["float32_rounding"] == 1, k
    # a string value as the main other token
    q = {ref: {**r, "alternatives": [r["alternatives"][0][:2] + [[' "', math.log(0.2)]]], "p_mass": 0.8,
               "lp_true": r["lp_true"] + math.log(0.8), "lp_false": r["lp_false"] + math.log(0.8)}
         for ref, r in models["good:1b"].items()}
    assert sr.mass_check(q)["verdict"].startswith("below 1: mostly"), sr.mass_check(q)["verdict"]


def main() -> None:
    check_triage()
    check_apply()
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        synth(t / "preds.jsonl")
        models = sr.load(t / "preds.jsonl")
        assert models["good:1b"]["zammad:0"]["log_odds"] != 99.0, "latest prediction wins"
        assert models["good:1b"]["zammad:1"]["log_odds"] != -99.0, "other score versions are ignored"
        assert sr.load(t / "preds.jsonl", score_version="any")["good:1b"]["zammad:1"]["log_odds"] == -99.0
        assert len(sr.pairs(models["good:1b"])) == 1000, "train and test together"
        check_mass(models)
        sat = sr.evaluate({"saturated:1b": models["saturated:1b"]}, None)["saturated:1b"]
        assert sat["auc"] > 0.95, sat["auc"]  # p_spam alone (all 1.0) would give 0.5
        assert sat["triage"]["t_spam"] > 38 and sat["triage"]["spam_auto"] > 0, sat["triage"]
        for m in models:
            data = sr.pairs(models[m])
            a = sr.auc_ci(data)
            assert abs(a[0] - brute_auc(data)) < 1e-12, m
            # AP by definition: mean precision at each spam ticket's rank (no ties here)
            srt = sorted(data, key=lambda x: -x[0])
            tp, precs = 0, []
            for i, (_, y, _) in enumerate(srt, 1):
                if y:
                    tp += 1
                    precs.append(tp / i)
            assert abs(sr.average_precision(data) - sum(precs) / len(precs)) < 1e-9, m
            # triage against brute force: no legitimate ticket above t_spam, no spam below t_legit
            tr = sr.triage(data)
            assert not any(sc > tr["t_spam"] and not y for sc, y, _ in data), m
            assert tr["separated"] or not any(sc < tr["t_legit"] and y for sc, y, _ in data), m
            assert tr["spam_auto"] + tr["legit_auto"] + tr["human"] == len(data), m
        # DeLong standard error vs a bootstrap
        data = sr.pairs(models["weak:1b"])
        a, lo, hi = sr.auc_ci(data)
        rng = random.Random(1)
        boots = sorted(brute_auc(rng.choices(data, k=len(data))) for _ in range(300))
        b_lo, b_hi = boots[7], boots[292]
        assert abs((hi - lo) - (b_hi - b_lo)) < 0.03, (lo, hi, b_lo, b_hi)
        d, p = sr.delong_paired(data, data)
        assert d == 0 and p == 1.0
        d, p = sr.delong_paired(sr.pairs(models["good:1b"]), data)
        assert d > 0.1 and p < 0.001, (d, p)
        # thresholds set on train, checked on test, against brute force
        res = sr.evaluate(models, "llama3.1:8b")
        for m in models:
            f, c = res[m]["triage_fit"], res[m]["triage_check"]
            train, test = sr.pairs(models[m], "train"), sr.pairs(models[m], "test")
            assert f["n"] == len(train) == 700 and c["n"] == len(test) == 300, (f["n"], c["n"])
            assert not any(sc > f["t_spam"] and not y for sc, y, _ in train), m
            assert c["spam_fp"] == sum(sc > f["t_spam"] and not y for sc, y, _ in test), m
            assert c["spam_auto"] + c["spam_fp"] + c["legit_auto"] + c["legit_fn"] + c["human"] == 300, m
            assert res[m]["triage"]["n"] == 1000, m
        assert sum(res[m]["triage_check"]["spam_fp"] + res[m]["triage_check"]["legit_fn"] for m in models) > 0, \
            "with 6 models some test errors are expected"
        # shifting does not change the ranking: same AUC as good, but its own answer misses most spam
        res = sr.evaluate(models, "llama3.1:8b")
        shy, good = res["shy:1b"], res["good:1b"]
        assert abs(shy["auc"] - good["auc"]) < 0.03
        assert shy["own"]["recall"] < 0.2 and good["own"]["recall"] > 0.8, (shy["own"], good["own"])
        assert sr.upper95(0, 108) < 0.028 and sr.upper95(0, 108) > 0.027

        out = subprocess.run([sys.executable, "-I", str(HERE / "spam_report.py"), str(t / "preds.jsonl"),
                              "--html", str(t / "r.html"), "--csv-dir", str(t / "csv"), "--json", str(t / "r.json")],
                             capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        print(out.stdout)
        assert "5b. those thresholds applied to test" in out.stdout
        for name in ("summary", "triage", "p_mass", "roc", "pr", "calibration", "distribution"):
            rows = list(csv.reader((t / "csv" / f"{name}.csv").open()))
            assert len(rows) > 4, name
        doc = (t / "r.html").read_text()
        HTMLParser().feed(doc)
        svgs = doc.count("<svg")
        assert svgs == 2 + 4 * 6, svgs  # triage + AUC charts, 4 small-multiple sets of 6 models
        for chunk in doc.split("<svg")[1:]:  # every svg is well-formed XML
            ET.fromstring("<svg" + chunk.split("</svg>")[0] + "</svg>")
        json.loads((t / "r.json").read_text().replace("NaN", "null").replace("Infinity", "null"))
        print(f"HTML {len(doc) // 1024} KB, {svgs} charts")
    print("all ok")


if __name__ == "__main__":
    main()
