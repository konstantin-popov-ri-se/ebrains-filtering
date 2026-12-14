# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""RQ1: evaluate the models' spam scores (from spam_models.py run) and present the results.

    python3 spam_report.py preds.jsonl --html rq1-report.html --csv-dir rq1-csv
    python3 spam_report.py preds.jsonl --fit train --check test --allow 1

Reads only the predictions file: per model and ticket the ref, spam label (labels.spam, the ground
truth) and the score spam_models.py derived from the token log-probabilities: the log-odds
log P(true) - log P(false), unrounded, with P(spam) = 1 / (1 + exp(-log-odds)). No ticket text, no
Ollama, no network. When a ticket was classified more than once, the latest prediction counts.

The models are not trained, so ranking, distributions and checks use all tickets. Only the two
triage thresholds are fitted: they are set on --fit (default train) and checked on --check (default
test), which played no part in setting them. The split in tickets.jsonl is by time (train before
2026-07-01), so this mimics thresholds set on past tickets and applied to later ones.
Per model:

  p_mass        check of P(true) + P(false) at the answer position: exactly 1 everywhere (Ollama
                renormalises after the schema), close to 1 (as expected), or lower (the model often
                wanted to write something else; the most frequent other tokens are listed); also
                checks that the stored scores are consistent with each other
  ranking       AUC: the probability that a random spam ticket scores higher than a random
                legitimate one, ties counted half; equal to the area under the ROC curve. With its
                95% interval and the paired test against --reference (DeLong); average precision
  probability   Brier score, log loss, expected calibration error (ECE, 10 bins of P(spam))
  distribution  quantiles of the log-odds for spam and for legitimate tickets
  triage        two thresholds that split the tickets into three groups:
                  certain spam   log-odds above every legitimate --fit ticket's
                  certain legit  log-odds below every spam --fit ticket's
                  human review   everything in between
                with --allow k, up to k errors on each side on --fit. On --check the report counts
                the tickets in each group and the errors: legitimate tickets in "certain spam" (would
                be closed) and spam in "certain legit" (passed on), with the error rates and their
                one-sided 95% upper bounds (Clopper-Pearson). The ticket that sets each threshold is
                named (ref only), so its label can be checked. For comparison also the thresholds
                set on all tickets and applied to the same (no errors there by construction).
  own answer    the model's own true/false answer (log-odds >= 0): TP, FP, FN, TN

Outputs: a console summary; --csv-dir: summary.csv, triage.csv, p_mass.csv, roc.csv, pr.csv,
calibration.csv, distribution.csv; --html: one self-contained page with tables and charts, light
and dark. All outputs hold aggregates, refs and vocabulary tokens only.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import html
import json
import math
import re
import statistics
from pathlib import Path

EPS = 1e-6
FLOAT32_TOL = 1e-4  # log-probabilities up to this far above 0 are float32 rounding


# ---- data ---------------------------------------------------------------------------------------
def load(path: Path, prompt_version: str = "spam-v1", score_version: str = "logodds-v2") -> dict[str, dict[str, dict]]:
    """model -> ref -> latest prediction row of the given prompt and score version ("any": all)."""
    models: dict[str, dict[str, dict]] = {}
    for line in path.open():
        r = json.loads(line)
        if r.get("prompt_version", "spam-v1") != prompt_version:
            continue
        if score_version != "any" and r.get("score_version") != score_version:
            continue
        models.setdefault(r["model"], {})[r["ref"]] = r
    return models


def score_of(r: dict) -> float:
    """The log-odds log P(true) - log P(false); for older runs without it, the log-odds of p_spam."""
    if r.get("log_odds") is not None:
        return r["log_odds"]
    return logit(r["p_spam"])


def pairs(rows: dict[str, dict], split: str = "all") -> list[tuple[float, bool, str]]:
    """(log-odds of spam, is spam, ref) for the valid predictions. All ranking uses the log-odds,
    which keep their resolution where probabilities round to 0 or 1."""
    return [(score_of(r), bool(r["expected_spam"]), ref) for ref, r in rows.items()
            if r.get("p_spam") is not None and r.get("pred_spam") is not None
            and (split == "all" or r.get("split") == split)]


# ---- statistics ---------------------------------------------------------------------------------
def delong_parts(data: list[tuple[float, bool, str]]) -> tuple[float, list[float], list[float]] | None:
    """AUC and DeLong's structural components (one per spam ticket, one per legitimate ticket)."""
    pos = [s for s, y, _ in data if y]
    neg = [s for s, y, _ in data if not y]
    if not pos or not neg:
        return None
    sneg, spos = sorted(neg), sorted(pos)
    v10 = [(bisect.bisect_left(sneg, x) + 0.5 * (bisect.bisect_right(sneg, x) - bisect.bisect_left(sneg, x))) / len(neg)
           for x in pos]
    v01 = [(len(pos) - bisect.bisect_right(spos, y) + 0.5 * (bisect.bisect_right(spos, y) - bisect.bisect_left(spos, y)))
           / len(pos) for y in neg]
    return statistics.fmean(v10), v10, v01


def var(xs: list[float]) -> float:
    return statistics.variance(xs) if len(xs) > 1 else 0.0


def cov(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    return sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / (len(xs) - 1)


def auc_ci(data) -> tuple[float, float, float] | None:
    parts = delong_parts(data)
    if not parts:
        return None
    a, v10, v01 = parts
    se = math.sqrt(var(v10) / len(v10) + var(v01) / len(v01))
    return a, max(0.0, a - 1.96 * se), min(1.0, a + 1.96 * se)


def delong_paired(a_data, b_data) -> tuple[float, float] | None:
    """(AUC_a - AUC_b, two-sided p) on the tickets both models answered."""
    common = {ref for _, _, ref in a_data} & {ref for _, _, ref in b_data}
    a = sorted((x for x in a_data if x[2] in common), key=lambda x: x[2])
    b = sorted((x for x in b_data if x[2] in common), key=lambda x: x[2])
    pa, pb = delong_parts(a), delong_parts(b)
    if not pa or not pb:
        return None
    # components are in the order of positives / negatives as they appear in a and b (same ref order)
    d = pa[0] - pb[0]
    v = (var(pa[1]) + var(pb[1]) - 2 * cov(pa[1], pb[1])) / len(pa[1]) \
        + (var(pa[2]) + var(pb[2]) - 2 * cov(pa[2], pb[2])) / len(pa[2])
    if v <= 0:
        return d, 1.0 if d == 0 else 0.0
    return d, math.erfc(abs(d) / math.sqrt(v) / math.sqrt(2))


def roc_points(data) -> list[tuple[float, float, float]]:
    """(threshold, false-alarm rate, recall), threshold descending, from (1, 0, 0) to (0, 1, 1)."""
    P = sum(y for _, y, _ in data)
    N = len(data) - P
    pts, tp, fp = [(math.inf, 0.0, 0.0)], 0, 0
    srt = sorted(data, key=lambda x: -x[0])
    i = 0
    while i < len(srt):
        t = srt[i][0]
        while i < len(srt) and srt[i][0] == t:
            tp += srt[i][1]
            fp += not srt[i][1]
            i += 1
        pts.append((t, fp / N if N else 0.0, tp / P if P else 0.0))
    return pts


def average_precision(data) -> float | None:
    P = sum(y for _, y, _ in data)
    if not P:
        return None
    ap, tp, fp, prev_r = 0.0, 0, 0, 0.0
    srt = sorted(data, key=lambda x: -x[0])
    i = 0
    while i < len(srt):
        t = srt[i][0]
        while i < len(srt) and srt[i][0] == t:
            tp += srt[i][1]
            fp += not srt[i][1]
            i += 1
        r = tp / P
        ap += (r - prev_r) * tp / (tp + fp)
        prev_r = r
    return ap


def pr_points(data) -> list[tuple[float, float, float]]:
    """(threshold, recall, precision)."""
    P = sum(y for _, y, _ in data)
    out, tp, fp = [], 0, 0
    srt = sorted(data, key=lambda x: -x[0])
    i = 0
    while i < len(srt):
        t = srt[i][0]
        while i < len(srt) and srt[i][0] == t:
            tp += srt[i][1]
            fp += not srt[i][1]
            i += 1
        out.append((t, tp / P if P else 0.0, tp / (tp + fp)))
    return out


def brier(data, f=None) -> float:
    f = f or sigmoid
    return statistics.fmean((f(p) - y) ** 2 for p, y, _ in data)


def logloss(data, f=None) -> float:
    f = f or sigmoid
    return -statistics.fmean(math.log(min(1 - EPS, max(EPS, f(p)))) if y else math.log(min(1 - EPS, max(EPS, 1 - f(p))))
                             for p, y, _ in data)


def calibration_bins(data, f=None, bins: int = 10) -> list[dict]:
    f = f or sigmoid
    out = []
    for k in range(bins):
        lo, hi = k / bins, (k + 1) / bins
        sel = [(f(p), y) for p, y, _ in data if lo <= f(p) < hi or (k == bins - 1 and f(p) == 1.0)]
        if sel:
            out.append({"bin": k, "lo": lo, "hi": hi, "n": len(sel), "mean_p": statistics.fmean(p for p, _ in sel),
                        "spam_share": sum(y for _, y in sel) / len(sel)})
    return out


def ece(data, f=None) -> float:
    n = len(data)
    return sum(b["n"] / n * abs(b["mean_p"] - b["spam_share"]) for b in calibration_bins(data, f))


def logit(p: float) -> float:
    p = min(1 - EPS, max(EPS, p))
    return math.log(p / (1 - p))


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    e = math.exp(z)
    return e / (1 + e)


def binom_cdf(k: int, n: int, p: float) -> float:
    if p <= 0:
        return 1.0
    if p >= 1:
        return 0.0 if k < n else 1.0
    lp, lq = math.log(p), math.log1p(-p)
    return sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq)
               for i in range(k + 1))


def upper95(k: int, n: int) -> float | None:
    if n == 0:
        return None
    if k >= n:
        return 1.0
    lo, hi = k / n, 1.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if binom_cdf(k, n, mid) > 0.05 else (lo, mid)
    return hi


def apply_triage(data, t_spam: float, t_legit: float) -> dict:
    """Sort tickets into the three groups by given thresholds and count what landed where.

    certain spam:  log-odds > t_spam
    certain legit: log-odds < t_legit; when t_legit > t_spam the zones would overlap (the classes were
                   separated where the thresholds were set, or --allow), and one cut decides:
                   log-odds <= t_spam
    human review:  the rest
    spam_fp: legitimate tickets in "certain spam"; legit_fn: spam tickets in "certain legit"."""
    P = sum(y for _, y, _ in data)
    N = len(data) - P
    sep = t_legit > t_spam
    c = {"spam_auto": 0, "spam_fp": 0, "legit_auto": 0, "legit_fn": 0, "human": 0, "human_spam": 0}
    for sc, y, _ in data:
        if sc > t_spam:
            c["spam_auto" if y else "spam_fp"] += 1
        elif (sc <= t_spam) if sep else (sc < t_legit):
            c["legit_fn" if y else "legit_auto"] += 1
        else:
            c["human"] += 1
            c["human_spam"] += y
    n = len(data)
    return {"n": n, "spam": P, "legit": N, "t_spam": t_spam, "t_legit": t_legit, "separated": sep, **c,
            "spam_auto_share": c["spam_auto"] / P if P else None, "legit_auto_share": c["legit_auto"] / N if N else None,
            "human_share": c["human"] / n if n else None,
            "fp_rate": c["spam_fp"] / N if N else None, "fn_rate": c["legit_fn"] / P if P else None,
            "fp_rate_upper95": upper95(c["spam_fp"], N), "fn_rate_upper95": upper95(c["legit_fn"], P)}


def triage(data, allow: int = 0) -> dict:
    """Set the two thresholds on `data` and apply them to the same tickets.

    t_spam:  the (allow+1)-th highest log-odds of a legitimate ticket: above it at most `allow`
             legitimate tickets (false positives)
    t_legit: the (allow+1)-th lowest log-odds of a spam ticket: below it at most `allow` spam tickets
             (false negatives)
    See apply_triage for the groups. Also names the ticket that sets each threshold."""
    spam = sorted(sc for sc, y, _ in data if y)
    legit = sorted((sc for sc, y, _ in data if not y), reverse=True)
    if not spam or not legit:
        return {"allow": allow, "n": len(data), "spam": len(spam), "legit": len(legit)}
    t_spam = legit[allow] if allow < len(legit) else -math.inf
    t_legit = spam[allow] if allow < len(spam) else math.inf
    out = {"allow": allow, **apply_triage(data, t_spam, t_legit)}
    setter = lambda t, want: next((ref for sc, y, ref in data if sc == t and y == want), None)  # noqa: E731
    out.update({"t_spam_ref": setter(t_spam, False), "t_legit_ref": setter(t_legit, True),
                "ties_at_t_spam": sum(sc == t_spam for sc, _, _ in data) - 1,
                "ties_at_t_legit": sum(sc == t_legit for sc, _, _ in data) - 1})
    return out


def answer_word(token: str) -> str | None:
    """As in spam_models.py: "true"/"false" when the token spells (the beginning of) that word."""
    m = re.match(r"[a-z]+", token.split(":")[-1].lower().lstrip(' "\n\t\r'))
    if not m:
        return None
    w = m.group(0)
    return "true" if "true".startswith(w) else "false" if "false".startswith(w) else None


def mass_check(rows: dict[str, dict], min_tickets: int = 5) -> dict:
    """How P(true) + P(false) at the answer position deviates from 1, and whether the stored scores agree.

    Other tokens: at the deciding position, the probability that went to tokens that are neither
    true nor false, added up per token over all tickets; listed only when the token appears in at
    least `min_tickets` tickets (vocabulary like null or a line break, not ticket content)."""
    ms = [(r["p_mass"], r) for r in rows.values() if r.get("p_mass") is not None]
    out: dict = {"n": len(ms)}
    if not ms:
        out["verdict"] = "not recorded (older run)"
        return out
    vals = sorted(m for m, _ in ms)
    out.update({
        "min": vals[0], "p01": vals[int(0.01 * len(vals))], "median": statistics.median(vals),
        "exactly_1": sum(abs(m - 1) < 1e-6 for m in vals),
        "below_0_99": sum(m < 0.99 for m in vals), "below_0_9": sum(m < 0.9 for m in vals),
        "above_1": sum(m > 1 + FLOAT32_TOL for m in vals),
        "wrong_below_0_9": sum(m < 0.9 and bool(r["pred_spam"]) != bool(r["expected_spam"]) for m, r in ms),
        "wrong_all": sum(bool(r["pred_spam"]) != bool(r["expected_spam"]) for _, r in ms),
    })
    # Ollama computes in float32: a certain token can come back with log-probability 0, and adding a
    # spelling variant's tiny probability then gives a log-probability just above 0. That is rounding.
    problems = {"missing fields": 0, "log-probability > 0": 0, "log_odds != lp_true - lp_false": 0,
                "p_spam != sigmoid(log_odds)": 0, "p_mass != P(true) + P(false)": 0}
    rounding = 0
    for _, r in ms:
        lt, lf, lo, p = r.get("lp_true"), r.get("lp_false"), r.get("log_odds"), r.get("p_spam")
        if None in (lt, lf, lo, p):
            problems["missing fields"] += 1
            continue
        rounding += max(lt, lf) > 0 and max(lt, lf) <= FLOAT32_TOL
        problems["log-probability > 0"] += max(lt, lf) > FLOAT32_TOL
        problems["log_odds != lp_true - lp_false"] += abs(lo - (lt - lf)) > 1e-6
        problems["p_spam != sigmoid(log_odds)"] += abs(p - sigmoid(lo)) > 1e-6
        problems["p_mass != P(true) + P(false)"] += abs(r["p_mass"] - (math.exp(lt) + math.exp(lf))) > 1e-6
    bad = sum(1 for _, r in ms if r.get("lp_true") is None or r.get("lp_false") is None
              or max(r["lp_true"], r["lp_false"]) > FLOAT32_TOL or abs(r["log_odds"] - (r["lp_true"] - r["lp_false"])) > 1e-6
              or abs(r["p_spam"] - sigmoid(r["log_odds"])) > 1e-6
              or abs(r["p_mass"] - (math.exp(r["lp_true"]) + math.exp(r["lp_false"]))) > 1e-6)
    out["inconsistent"] = bad
    out["problems"] = {k: v for k, v in problems.items() if v}
    out["float32_rounding"] = rounding
    other: dict[str, float] = {}
    seen: dict[str, int] = {}
    for _, r in ms:
        alts = (r.get("alternatives") or [[]])[-1]
        for tok, lp in alts:
            if answer_word(tok) is None:
                other[tok] = other.get(tok, 0.0) + math.exp(lp)
                seen[tok] = seen.get(tok, 0) + 1
    out["other_tokens"] = sorted(((t, v / len(ms)) for t, v in other.items() if seen[t] >= min_tickets),
                                 key=lambda x: -x[1])[:5]
    if out["above_1"] or bad:
        out["verdict"] = "INCONSISTENT: check the predictions"
    elif out["exactly_1"] == len(vals):
        out["verdict"] = "exactly 1: Ollama renormalises after the schema; p_mass carries no information"
    elif out["median"] >= 0.99 and out["below_0_9"] <= 0.01 * len(vals):
        out["verdict"] = "close to 1, as expected"
    else:
        top = out["other_tokens"][0][0] if out["other_tokens"] else ""
        if top.strip().startswith('"'):
            out["verdict"] = (f"below 1: mostly {top!r}, a string value the schema forbids; the score (true vs false) "
                              f"is what the schema lets the model choose between")
        else:
            out["verdict"] = "LOW: the model often wanted to write something other than true/false"
    return out


def at_threshold(data, t: float) -> dict:
    tp = sum(p >= t and y for p, y, _ in data)
    fp = sum(p >= t and not y for p, y, _ in data)
    P = sum(y for _, y, _ in data)
    N = len(data) - P
    return {"threshold": t, "tp": tp, "fp": fp, "fn": P - tp, "tn": N - fp,
            "recall": tp / P if P else None, "fa_rate": fp / N if N else None, "fa_upper95": upper95(fp, N),
            "precision": tp / (tp + fp) if tp + fp else None}


def quantiles(xs: list[float], qs=(0.1, 0.25, 0.5, 0.75, 0.9)) -> list[float]:
    if not xs:
        return [math.nan] * len(qs)
    s = sorted(xs)
    return [s[min(len(s) - 1, int(q * len(s)))] for q in qs]


# ---- evaluation ---------------------------------------------------------------------------------
def evaluate(models: dict, reference: str | None, allow: int = 0, fit: str = "train", check: str = "test") -> dict:
    res: dict = {}
    for model, rows in models.items():
        data = pairs(rows)
        if not data:
            continue
        P = sum(y for _, y, _ in data)
        ci = auc_ci(data)
        own = at_threshold(data, 0.0)
        m = {"n": len(rows), "valid": len(data), "invalid": len(rows) - len(data), "spam": P, "legit": len(data) - P,
             "from_logprobs": sum(1 for r in rows.values() if r.get("pred_spam") is not None
                                  and (r.get("log_odds") is not None or 0 < (r.get("p_spam") or 0) < 1)),
             "bounded": sum(1 for r in rows.values() if r.get("bounded")),
             "two_positions": sum(1 for r in rows.values() if (r.get("answer_positions") or 0) > 1),
             "splits": {k: sum(1 for r in rows.values() if r.get("split") == k) for k in ("train", "test")},
             "mass": mass_check(rows),
             "auc": ci[0] if ci else None, "auc_lo": ci[1] if ci else None, "auc_hi": ci[2] if ci else None,
             "ap": average_precision(data), "spam_share": P / len(data),
             "brier": brier(data), "logloss": logloss(data), "ece": ece(data),
             "q_spam": quantiles([p for p, y, _ in data if y]), "q_legit": quantiles([p for p, y, _ in data if not y]),
             "latency_median_s": statistics.median(r["latency_s"] for r in rows.values() if r.get("latency_s") is not None),
             "roc": roc_points(data), "pr": pr_points(data), "calibration": calibration_bins(data),
             "hist_spam": hist([p for p, y, _ in data if y]), "hist_legit": hist([p for p, y, _ in data if not y]),
             "own": own, "triage": triage(data, allow)}
        # thresholds set on the `fit` split, checked on the `check` split
        fitted = triage(pairs(rows, fit), allow)
        m["triage_fit"] = fitted
        check_data = pairs(rows, check)
        m["triage_check"] = (apply_triage(check_data, fitted["t_spam"], fitted["t_legit"])
                             if "t_spam" in fitted and check_data else {"n": len(check_data)})
        for tr in (m["triage"], fitted):
            for side in ("t_spam", "t_legit"):
                tr[side + "_bounded"] = bool(rows.get(tr.get(side + "_ref"), {}).get("bounded"))
        if reference and reference in models and reference != model:
            m["vs_reference"] = delong_paired(data, pairs(models[reference]))
        m["fit"], m["check"] = fit, check
        res[model] = m
    return res


HIST_LO, HIST_HI, HIST_BINS = -40.0, 40.0, 20


def hist(xs: list[float], bins: int = HIST_BINS) -> list[float]:
    """Share of the class in each of `bins` equal-width log-odds bins from HIST_LO to HIST_HI
    (values beyond the ends go to the end bins)."""
    c = [0] * bins
    w = (HIST_HI - HIST_LO) / bins
    for x in xs:
        c[min(bins - 1, max(0, int((x - HIST_LO) // w)))] += 1
    return [v / len(xs) if xs else 0.0 for v in c]


# ---- console ------------------------------------------------------------------------------------
def fmt(v, d=3) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{v:.{d}f}" if isinstance(v, float) else str(v)


def print_report(res: dict, reference: str | None, allow: int, fit: str = "train", check: str = "test") -> None:
    order = list(res)
    first = next(iter(res.values()))
    print(f"ranking and checks on all tickets (nothing fitted); triage thresholds set on {fit}, checked on {check}.")
    print(f"Score = log-odds log P(true) - log P(false)")
    print(f"from the token log-probabilities; P(spam) = 1 / (1 + exp(-log-odds)); ground truth = labels.spam")

    print(f"\n1. coverage")
    print(f"   {'model':<22} {'tickets':>7} {'valid':>6} {'spam':>5} {'legit':>6} {'from logprobs':>13} {'bounded':>7} "
          f"{'2 positions':>11}")
    for m in order:
        r = res[m]
        print(f"   {m[:22]:<22} {r['n']:>7} {r['valid']:>6} {r['spam']:>5} {r['legit']:>6} {r['from_logprobs']:>13} "
              f"{r['bounded']:>7} {r['two_positions']:>11}")
    print("   from logprobs < valid: some scores are only the bare answer (0 or 1). bounded: true or false was not among")
    print("   the returned alternatives, so its log-probability is a bound. 2 positions: a space came before the answer")
    if len({(r["valid"], r["spam"]) for r in res.values()}) > 1:
        print("   NOTE: the models were scored on different tickets (invalid answers, or a run not finished)")

    print(f"\n2. P(true) + P(false) at the answer position (p_mass)")
    print(f"   {'model':<22} {'n':>6} {'min':>8} {'1%':>8} {'median':>8} {'=1':>6} {'<0.99':>6} {'<0.9':>5} "
          f"{'wrong <0.9':>10}  verdict")
    for m in order:
        k = res[m]["mass"]
        if not k["n"]:
            print(f"   {m[:22]:<22} {0:>6}  {k['verdict']}")
            continue
        print(f"   {m[:22]:<22} {k['n']:>6} {k['min']:>8.4f} {k['p01']:>8.4f} {k['median']:>8.5f} {k['exactly_1']:>6} "
              f"{k['below_0_99']:>6} {k['below_0_9']:>5} {k['wrong_below_0_9']:>10}  {k['verdict']}")
        if k["inconsistent"] or k["above_1"]:
            print(f"   {'':<22} inconsistent rows {k['inconsistent']}: {k['problems']}; p_mass > 1: {k['above_1']}")
        if k["float32_rounding"]:
            print(f"   {'':<22} {k['float32_rounding']} rows with a log-probability just above 0 (float32 rounding, harmless)")
        if k["other_tokens"] and not k["exactly_1"] == k["n"]:
            print(f"   {'':<22} other tokens (mean P): "
                  + ", ".join(f"{t!r} {v:.2g}" for t, v in k["other_tokens"]))
    print("   =1: exactly 1 (renormalised). wrong <0.9: of the tickets below 0.9, how many the model answered wrongly")

    print(f"\n3. ranking and probability quality")
    print(f"   {'model':<22} {'AUC':>6} {'95% CI':>13} {'ΔAUC vs ref':>11} {'p':>7} {'AP':>6} "
          f"{'Brier':>6} {'logloss':>7} {'ECE':>6}")
    for m in order:
        r = res[m]
        d = r.get("vs_reference")
        print(f"   {m[:22]:<22} {fmt(r['auc']):>6} {fmt(r['auc_lo']):>6}-{fmt(r['auc_hi']):<6} "
              f"{(f'{d[0]:+.3f}' if d else '-'):>11} {(f'{d[1]:.3f}' if d else '-'):>7} {fmt(r['ap']):>6} "
              f"{fmt(r['brier']):>6} {fmt(r['logloss']):>7} {fmt(r['ece']):>6}")
    print("   AUC = probability that a random spam ticket scores higher than a random legitimate one, ties counted half")
    print("   (= area under the ROC curve; 0.5 = chance, 1 = perfect separation). It measures the ranking only.")
    print(f"   ΔAUC, p: paired DeLong test against {reference or '-'}. AP = average precision "
          f"(spam share {fmt(first['spam_share'], 2)}: the AP of a random ranking). Brier, logloss, ECE: lower is better")

    print(f"\n4. log-odds distribution (10th / 25th / median / 75th / 90th percentile; 0 = P(spam) 0.5)")
    print(f"   {'model':<22} {'spam':<36} {'legitimate':<36}")
    for m in order:
        r = res[m]
        q = lambda xs: " ".join(f"{x:6.1f}" for x in xs)  # noqa: E731
        print(f"   {m[:22]:<22} {q(r['q_spam']):<36} {q(r['q_legit']):<36}")

    errs = f"up to {allow} error(s) on each side" if allow else "no errors"
    print(f"\n5. triage: certain spam / human review / certain legitimate")
    print(f"\n5a. thresholds set on {fit} ({errs} there)")
    print(f"   {'model':<22} {'spam above':>10} {'P(spam)':>9} {'legit below':>11} {'P(spam)':>9} {'human':>12}  set by "
          f"(ref; check its label)")
    for m in order:
        t = res[m]["triage_fit"]
        if "t_spam" not in t:
            print(f"   {m[:22]:<22} (needs both spam and legitimate tickets in {fit})")
            continue
        note = lambda side: ((" bounded" if t[side + "_bounded"] else "")  # noqa: E731
                             + (f" +{t['ties_at_' + side]} tied" if t["ties_at_" + side] else ""))
        print(f"   {m[:22]:<22} {t['t_spam']:>10.2f} {pfmt(t['t_spam']):>9} {t['t_legit']:>11.2f} {pfmt(t['t_legit']):>9} "
              f"{t['human']:>5} {t['human_share']:>6.1%}  legit {t['t_spam_ref']}{note('t_spam')}, "
              f"spam {t['t_legit_ref']}{note('t_legit')}" + ("  separated" if t["separated"] else ""))

    if check != fit:
        print(f"\n5b. those thresholds applied to {check}")
        print(f"   {'model':<22} {'certain spam':>12} {'wrong':>5} {'certain legit':>13} {'wrong':>5} {'human':>12} "
              f"{'FP rate':>7} {'≤95%':>6} {'FN rate':>7} {'≤95%':>6} {'spam caught':>11} {'legit passed':>12}")
        for m in order:
            c = res[m]["triage_check"]
            if "t_spam" not in c:
                print(f"   {m[:22]:<22} (no thresholds, or no tickets in {check})")
                continue
            print(f"   {m[:22]:<22} {c['spam_auto'] + c['spam_fp']:>12} {c['spam_fp']:>5} "
                  f"{c['legit_auto'] + c['legit_fn']:>13} {c['legit_fn']:>5} {c['human']:>5} {fmt(c['human_share'] * 100, 1):>5}% "
                  f"{fmt(c['fp_rate']):>7} {fmt(c['fp_rate_upper95']):>6} {fmt(c['fn_rate']):>7} {fmt(c['fn_rate_upper95']):>6} "
                  f"{fmt(c['spam_auto_share'] * 100 if c['spam_auto_share'] is not None else None, 1):>10}% "
                  f"{fmt(c['legit_auto_share'] * 100 if c['legit_auto_share'] is not None else None, 1):>11}%")
        print("   wrong: legitimate tickets in 'certain spam' (would be closed), spam in 'certain legit' (passed on).")
        print(f"   FP rate = wrong / legitimate tickets, FN rate = wrong / spam tickets in {check}, each with its one-sided 95%")
        print("   upper bound (Clopper-Pearson). spam caught / legit passed: correctly decided share of each class")

    print(f"\n5c. for comparison: thresholds set on all tickets and applied to the same ({errs} by construction)")
    print(f"   {'model':<22} {'spam above':>10} {'legit below':>11} {'certain spam':>13} {'certain legit':>14} {'human':>12}")
    for m in order:
        t = res[m]["triage"]
        if "t_spam" not in t:
            continue
        print(f"   {m[:22]:<22} {t['t_spam']:>10.2f} {t['t_legit']:>11.2f} {t['spam_auto']:>5} {t['spam_auto_share']:>7.1%} "
              f"{t['legit_auto']:>5} {t['legit_auto_share']:>8.1%} {t['human']:>5} {t['human_share']:>6.1%}")

    print(f"\n6. the model's own answer (log-odds >= 0)")
    print(f"   {'model':<22} {'TP':>5} {'FP':>4} {'FN':>5} {'TN':>5} {'recall':>7} {'FP rate':>7} {'prec':>6}")
    for m in order:
        p = res[m]["own"]
        print(f"   {m[:22]:<22} {p['tp']:>5} {p['fp']:>4} {p['fn']:>5} {p['tn']:>5} {fmt(p['recall']):>7} "
              f"{fmt(p['fa_rate']):>7} {fmt(p['precision']):>6}")


def pfmt(lo: float) -> str:
    """P(spam) for a log-odds threshold, with as many digits as it needs near 0 or 1."""
    p = sigmoid(lo)
    if 0.001 <= p <= 0.999:
        return f"{p:.3f}"
    return f"{p:.1e}" if p < 0.5 else f"1-{1 - p:.0e}" if 1 - p > 0 else f"1-e^{-lo:.0f}"


# ---- CSV ----------------------------------------------------------------------------------------
def write_csv(res: dict, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    keys = ["n", "valid", "invalid", "spam", "legit", "from_logprobs", "bounded", "two_positions", "auc", "auc_lo",
            "auc_hi", "ap", "brier", "logloss", "ece", "latency_median_s"]
    with (outdir / "summary.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", *keys, "dauc_vs_reference", "p_vs_reference"])
        for m, r in res.items():
            d = r.get("vs_reference") or (None, None)
            w.writerow([m, *[r[k] for k in keys], d[0], d[1]])
    tkeys = ["n", "spam", "legit", "t_spam", "t_legit", "separated", "spam_auto", "spam_fp", "legit_auto", "legit_fn",
             "human", "human_spam", "spam_auto_share", "legit_auto_share", "human_share", "fp_rate", "fp_rate_upper95",
             "fn_rate", "fn_rate_upper95", "t_spam_ref", "t_spam_bounded", "ties_at_t_spam", "t_legit_ref",
             "t_legit_bounded", "ties_at_t_legit"]
    with (outdir / "triage.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "variant", *tkeys, "t_spam_p", "t_legit_p"])
        for m, r in res.items():
            for variant, key in ((f"set on {r['fit']}", "triage_fit"), (f"set on {r['fit']}, applied to {r['check']}",
                                                                         "triage_check"), ("set on all, applied to all", "triage")):
                t = r[key]
                w.writerow([m, variant, *[t.get(k) for k in tkeys],
                            sigmoid(t["t_spam"]) if "t_spam" in t else None,
                            sigmoid(t["t_legit"]) if "t_legit" in t else None])
    mkeys = ["n", "min", "p01", "median", "exactly_1", "below_0_99", "below_0_9", "above_1", "wrong_below_0_9",
             "inconsistent", "verdict"]
    with (outdir / "p_mass.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", *mkeys, "other_tokens"])
        for m, r in res.items():
            k = r["mass"]
            w.writerow([m, *[k.get(c) for c in mkeys], json.dumps(k.get("other_tokens") or [])])
    for name, key, cols in (("roc", "roc", ["threshold_log_odds", "fa_rate", "recall"]),
                            ("pr", "pr", ["threshold_log_odds", "recall", "precision"])):
        with (outdir / f"{name}.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["model", *cols])
            for m, r in res.items():
                for row in r[key]:
                    w.writerow([m, *[None if isinstance(v, float) and math.isinf(v) else v for v in row]])
    with (outdir / "calibration.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "bin_lo", "bin_hi", "n", "mean_p", "spam_share"])
        for m, r in res.items():
            for b in r["calibration"]:
                w.writerow([m, b["lo"], b["hi"], b["n"], b["mean_p"], b["spam_share"]])
    with (outdir / "distribution.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        bw = (HIST_HI - HIST_LO) / HIST_BINS
        w.writerow(["model", "class", *[f"log-odds {HIST_LO + k * bw:g} to {HIST_LO + (k + 1) * bw:g}" for k in range(HIST_BINS)]])
        for m, r in res.items():
            w.writerow([m, "spam", *r["hist_spam"]])
            w.writerow([m, "legitimate", *r["hist_legit"]])


# ---- HTML ---------------------------------------------------------------------------------------
CSS = """
.viz-root{color-scheme:light;--surface-1:#ffffff;--page:#f9f9f9;--text-primary:#191919;--text-secondary:#666666;
--grid:#e7e7e7;--axis:#c2c2c2;--context:#d4d4d4;--series-1:#257de0;--series-2:#f47230;--border:rgba(11,11,11,.10)}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
--surface-1:#191919;--page:#0b0b0b;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;
--context:#3a3a3a;--series-1:#338ced;--series-2:#e76624;--border:rgba(255,255,255,.10)}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--page:#0b0b0b;--text-primary:#efefef;
--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;--context:#3a3a3a;--series-1:#338ced;--series-2:#e76624;
--border:rgba(255,255,255,.10)}
body{margin:0;background:var(--page);font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--text-primary)}
.viz-root{max-width:1180px;margin:0 auto;padding:24px}
h1{font-size:22px;margin:0 0 4px} h2{font-size:17px;margin:28px 0 4px} p{margin:4px 0 10px;line-height:1.45}
.sub{color:var(--text-secondary);font-size:13px}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:8px;padding:14px;margin:10px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:10px}
.panel{background:var(--surface-1);border:1px solid var(--border);border-radius:8px;padding:8px}
.card h3{font-size:14px;margin:0 0 6px} .panel h3{font-size:13px;margin:0 0 2px;font-weight:600} .panel .sub{font-size:11px}
svg text{font-family:inherit;font-size:10px;fill:var(--text-secondary)}
.gridline{stroke:var(--grid);stroke-width:1} .axis{stroke:var(--axis);stroke-width:1}
.ref{stroke:var(--axis);stroke-width:1} .ctx{fill:none;stroke:var(--context);stroke-width:1}
.s1{fill:none;stroke:var(--series-1);stroke-width:2} .s2{fill:none;stroke:var(--series-2);stroke-width:2}
.f1{fill:var(--series-1)} .f2{fill:var(--series-2)} .fh{fill:var(--context)} .dot1{fill:var(--series-1);stroke:var(--surface-1);stroke-width:2}
.thr{stroke:var(--text-secondary);stroke-width:1;stroke-dasharray:3 3}
.legend{display:flex;gap:16px;font-size:12px;color:var(--text-secondary);margin:4px 0}
.key{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
table{border-collapse:collapse;font-size:12px;width:100%} th,td{padding:4px 6px;text-align:right;
border-bottom:1px solid var(--grid);font-variant-numeric:tabular-nums} th:first-child,td:first-child{text-align:left}
th{color:var(--text-secondary);font-weight:600} details{margin:6px 0} summary{cursor:pointer;color:var(--text-secondary);font-size:12px}
"""


def esc(s) -> str:
    return html.escape(str(s))


def svg_frame(w: int, h: int, pad: tuple[int, int, int, int], xticks, yticks, xlab: str, ylab: str,
              xr=(0, 1), yr=(0, 1)) -> tuple[list[str], callable, callable]:
    """Axes, hairline grid and labels; returns svg parts and x/y scale functions."""
    l, t, r, b = pad
    X = lambda v: l + (v - xr[0]) / (xr[1] - xr[0]) * (w - l - r)  # noqa: E731
    Y = lambda v: h - b - (v - yr[0]) / (yr[1] - yr[0]) * (h - t - b)  # noqa: E731
    parts = []
    for v in yticks:
        parts.append(f'<line class="gridline" x1="{l}" x2="{w - r}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>'
                     f'<text x="{l - 4}" y="{Y(v) + 3:.1f}" text-anchor="end">{abs(v):g}</text>')
    for v in xticks:
        parts.append(f'<text x="{X(v):.1f}" y="{h - b + 12}" text-anchor="middle">{v:g}</text>')
    parts.append(f'<line class="axis" x1="{l}" x2="{w - r}" y1="{h - b}" y2="{h - b}"/>')
    parts.append(f'<text x="{(l + w - r) / 2:.1f}" y="{h - 2}" text-anchor="middle">{esc(xlab)}</text>')
    parts.append(f'<text transform="translate(10,{(t + h - b) / 2:.1f}) rotate(-90)" text-anchor="middle">{esc(ylab)}</text>')
    return parts, X, Y


def path(points, X, Y, cls: str, title: str = "") -> str:
    d = " ".join(f"{'M' if i == 0 else 'L'}{X(x):.1f},{Y(y):.1f}" for i, (x, y) in enumerate(points))
    return f'<path class="{cls}" d="{d}">' + (f"<title>{esc(title)}</title>" if title else "") + "</path>"


def thin(points: list, k: int = 300) -> list:
    if len(points) <= k:
        return points
    step = len(points) / k
    return [points[int(i * step)] for i in range(k)] + [points[-1]]


def chart_auc(res: dict, order: list[str]) -> str:
    """Dot + 95% interval per model, sorted by AUC: one series."""
    rows = [m for m in order if res[m]["auc"] is not None]
    lo = max(0.0, math.floor(min(res[m]["auc_lo"] for m in rows) * 20) / 20 - 0.05)
    w, rowh, l = 760, 26, 170
    h = 40 + rowh * len(rows)
    X = lambda v: l + (v - lo) / (1 - lo) * (w - l - 30)  # noqa: E731
    ticks = [round(lo + i * (1 - lo) / 5, 2) for i in range(6)]
    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="AUC with 95% interval per model">']
    for v in ticks:
        parts.append(f'<line class="gridline" x1="{X(v):.1f}" x2="{X(v):.1f}" y1="8" y2="{h - 24}"/>'
                     f'<text x="{X(v):.1f}" y="{h - 10}" text-anchor="middle">{v:.2f}</text>')
    for i, m in enumerate(sorted(rows, key=lambda m: -res[m]["auc"])):
        r, y = res[m], 20 + i * rowh
        tip = f"{m}: AUC {r['auc']:.3f} (95% {r['auc_lo']:.3f}-{r['auc_hi']:.3f})"
        parts.append(f'<text x="{l - 8}" y="{y + 4}" text-anchor="end" style="fill:var(--text-primary)">{esc(m)}</text>'
                     f'<g><title>{esc(tip)}</title><rect x="{l}" y="{y - 12}" width="{w - l}" height="{rowh}" fill="transparent"/>'
                     f'<line x1="{X(r["auc_lo"]):.1f}" x2="{X(r["auc_hi"]):.1f}" y1="{y}" y2="{y}" '
                     f'style="stroke:var(--series-1);stroke-width:2"/>'
                     f'<circle class="dot1" cx="{X(r["auc"]):.1f}" cy="{y}" r="5"/>'
                     f'<text x="{X(r["auc_hi"]) + 6:.1f}" y="{y + 3}">{r["auc"]:.3f}</text></g>')
    parts.append("</svg>")
    return "".join(parts)


def chart_triage(res: dict, order: list[str], key: str = "triage_check") -> str:
    """Per model one bar of the tickets: certain legitimate | human review | certain spam (errors in the tooltips)."""
    rows = [m for m in order if "t_spam" in res[m][key]]
    w, rowh, l, r_ = 760, 26, 170, 20
    h = 36 + rowh * len(rows)
    X = lambda v: l + v * (w - l - r_)  # noqa: E731
    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="triage shares per model">']
    for v in (0, 0.25, 0.5, 0.75, 1):
        parts.append(f'<line class="gridline" x1="{X(v):.1f}" x2="{X(v):.1f}" y1="8" y2="{h - 22}"/>'
                     f'<text x="{X(v):.1f}" y="{h - 8}" text-anchor="middle">{v:.0%}</text>')
    for i, m in enumerate(sorted(rows, key=lambda m: res[m][key]["human_share"])):
        t, y = res[m][key], 14 + i * rowh
        n = t["n"]
        groups = {"legit": t["legit_auto"] + t["legit_fn"], "human": t["human"], "spam": t["spam_auto"] + t["spam_fp"]}
        wrong = {"legit": f", {t['legit_fn']} of them spam", "human": f", {t['human_spam']} of them spam",
                 "spam": f", {t['spam_fp']} of them legitimate"}
        segs = [("legit", "f1", "certain legitimate"), ("human", "fh", "human review"), ("spam", "f2", "certain spam")]
        parts.append(f'<text x="{l - 8}" y="{y + 13}" text-anchor="end" style="fill:var(--text-primary)">{esc(m)}</text>')
        x = 0.0
        for g, cls, label in segs:
            share = groups[g] / n
            if share > 0:
                x0, x1 = X(x), X(x + share)
                parts.append(f'<rect class="{cls}" x="{x0 + (1 if x > 0 else 0):.1f}" y="{y}" '
                             f'width="{max(0.5, x1 - x0 - (2 if x > 0 else 1)):.1f}" height="18" rx="2">'
                             f'<title>{esc(m)}, {label}: {groups[g]} of {n} tickets ({share:.1%}){wrong[g]}</title></rect>')
            x += share
    parts.append("</svg>")
    return "".join(parts)


def small_multiples(res: dict, order: list[str], kind: str) -> str:
    out = ['<div class="grid">']
    w, h, pad = 210, 190, (30, 8, 8, 30)
    for m in order:
        r = res[m]
        if kind == "roc":
            parts, X, Y = svg_frame(w, h, pad, [0, 0.5, 1], [0, 0.5, 1], "false-alarm rate", "recall")
            parts.insert(0, f'<line class="ref" x1="{X(0)}" y1="{Y(0)}" x2="{X(1)}" y2="{Y(1)}"/>')
            for o in order:
                if o != m:
                    parts.append(path(thin([(fa, rec) for _, fa, rec in res[o]["roc"]]), X, Y, "ctx"))
            parts.append(path(thin([(fa, rec) for _, fa, rec in r["roc"]]), X, Y, "s1", f"{m}: ROC"))
            p = r["own"]
            parts.append(f'<circle class="dot1" cx="{X(p["fa_rate"]):.1f}" cy="{Y(p["recall"]):.1f}" r="4">'
                         f'<title>{esc(m)} at P(spam) ≥ 0.5: recall {p["recall"]:.3f}, false-alarm rate '
                         f'{p["fa_rate"]:.3f}</title></circle>')
            sub = f"AUC {r['auc']:.3f} · dot = P(spam) ≥ 0.5"
        elif kind == "pr":
            parts, X, Y = svg_frame(w, h, pad, [0, 0.5, 1], [0, 0.5, 1], "recall", "precision")
            base = r["spam_share"]
            parts.insert(0, f'<line class="ref" x1="{X(0)}" y1="{Y(base):.1f}" x2="{X(1)}" y2="{Y(base):.1f}"/>')
            for o in order:
                if o != m:
                    parts.append(path(thin([(rec, pr) for _, rec, pr in res[o]["pr"]]), X, Y, "ctx"))
            parts.append(path(thin([(rec, pr) for _, rec, pr in r["pr"]]), X, Y, "s1", f"{m}: precision-recall"))
            sub = f"AP {r['ap']:.3f} · line = spam share {base:.2f}"
        elif kind == "dist":
            ymax = max(max(r["hist_spam"]), max(r["hist_legit"]), 0.05)
            ymax = math.ceil(ymax * 10) / 10
            parts, X, Y = svg_frame(w, h, pad, [-40, -20, 0, 20, 40], [-ymax, 0, ymax], "log-odds of spam",
                                    "share of class", xr=(HIST_LO, HIST_HI), yr=(-ymax, ymax))
            step = (HIST_HI - HIST_LO) / HIST_BINS
            bw = X(HIST_LO + step) - X(HIST_LO)
            for k, (s, lg) in enumerate(zip(r["hist_spam"], r["hist_legit"])):
                a_, b_ = HIST_LO + k * step, HIST_LO + (k + 1) * step
                band = (f"log-odds {'≤ ' if k == 0 else ''}{a_:g} to {b_:g}{' and above' if k == HIST_BINS - 1 else ''}")
                x0 = X(a_) + 1
                if s:
                    parts.append(f'<rect class="f2" x="{x0:.1f}" y="{Y(s):.1f}" width="{bw - 2:.1f}" height="{Y(0) - Y(s) - 1:.1f}" rx="1">'
                                 f'<title>spam, {band}: {s:.1%} of spam</title></rect>')
                if lg:
                    parts.append(f'<rect class="f1" x="{x0:.1f}" y="{Y(0) + 1:.1f}" width="{bw - 2:.1f}" height="{Y(-lg) - Y(0) - 1:.1f}" rx="1">'
                                 f'<title>legitimate, {band}: {lg:.1%} of legitimate</title></rect>')
            parts.append(f'<line class="axis" x1="{X(HIST_LO)}" x2="{X(HIST_HI)}" y1="{Y(0):.1f}" y2="{Y(0):.1f}"/>')
            parts.append(f'<line class="ref" x1="{X(0):.1f}" x2="{X(0):.1f}" y1="{pad[1]}" y2="{h - pad[3]}"/>')
            t = r["triage_fit"]
            for key, label in (("t_legit", "certain legitimate below"), ("t_spam", "certain spam above")):
                if key in t and math.isfinite(t[key]):
                    xv = min(HIST_HI, max(HIST_LO, t[key]))
                    parts.append(f'<g><title>{label}: log-odds {t[key]:.2f} (P(spam) {pfmt(t[key])})</title>'
                                 f'<line class="thr" x1="{X(xv):.1f}" x2="{X(xv):.1f}" y1="{pad[1]}" y2="{h - pad[3]}"/>'
                                 f'<line x1="{X(xv):.1f}" x2="{X(xv):.1f}" y1="{pad[1]}" y2="{h - pad[3]}" '
                                 f'stroke="transparent" stroke-width="8"/></g>')
            sub = "spam above the axis, legitimate below · dashed = triage thresholds"
        else:  # calibration
            parts, X, Y = svg_frame(w, h, pad, [0, 0.5, 1], [0, 0.5, 1], "P(spam)", "spam share")
            parts.insert(0, f'<line class="ref" x1="{X(0)}" y1="{Y(0)}" x2="{X(1)}" y2="{Y(1)}"/>')
            parts.append(path([(b["mean_p"], b["spam_share"]) for b in r["calibration"]], X, Y, "s1", f"{m}: raw"))
            for b in r["calibration"]:
                parts.append(f'<circle class="dot1" cx="{X(b["mean_p"]):.1f}" cy="{Y(b["spam_share"]):.1f}" r="3.5">'
                             f'<title>P(spam) {b["lo"]:.1f}-{b["hi"]:.1f}: {b["n"]} tickets, mean P {b["mean_p"]:.3f}, '
                             f'spam share {b["spam_share"]:.3f}</title></circle>')
            sub = f"ECE {r['ece']:.3f}"
        out.append(f'<div class="panel"><h3>{esc(m)}</h3><div class="sub">{esc(sub)}</div>'
                   f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{esc(kind)} {esc(m)}">'
                   + "".join(parts) + "</svg></div>")
    out.append("</div>")
    return "".join(out)


def table(headers: list[str], rows: list[list]) -> str:
    return ("<table><tr>" + "".join(f"<th>{esc(h)}</th>" for h in headers) + "</tr>"
            + "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in row) + "</tr>" for row in rows) + "</table>")


def write_html(res: dict, reference: str | None, path_: Path, source: str, allow: int, fit: str = "train",
               check: str = "test") -> None:
    order = list(res)
    any_r = next(iter(res.values()))
    summary_rows = []
    for m in sorted(order, key=lambda m: -(res[m]["auc"] or 0)):
        r, d = res[m], res[m].get("vs_reference")
        summary_rows.append([m, r["valid"], fmt(r["auc"]), f"{fmt(r['auc_lo'])}–{fmt(r['auc_hi'])}",
                             f"{d[0]:+.3f} (p {d[1]:.3f})" if d else "–", fmt(r["ap"]), fmt(r["brier"]),
                             fmt(r["ece"]), fmt(r["latency_median_s"], 2)])
    tri_rows, fit_rows, all_rows = [], [], []
    for m in sorted(order, key=lambda m: res[m]["triage_check"].get("human_share") or 1):
        c, f = res[m]["triage_check"], res[m]["triage_fit"]
        if "t_spam" not in c:
            continue
        pct = lambda v: "–" if v is None else f"{v:.1%}"  # noqa: E731
        tri_rows.append([m, c["spam_auto"] + c["spam_fp"], c["spam_fp"], c["legit_auto"] + c["legit_fn"], c["legit_fn"],
                         f"{c['human']} ({pct(c['human_share'])})", fmt(c["fp_rate"]), fmt(c["fp_rate_upper95"]),
                         fmt(c["fn_rate"]), fmt(c["fn_rate_upper95"]), pct(c["spam_auto_share"]), pct(c["legit_auto_share"])])
    for m in order:
        f = res[m]["triage_fit"]
        if "t_spam" in f:
            flag = lambda side: (" †" if f[side + "_bounded"] else "") + (f" (+{f['ties_at_' + side]} tied)" if f["ties_at_" + side] else "")  # noqa: E731
            fit_rows.append([m, f"{f['t_spam']:.2f}", pfmt(f["t_spam"]), f"{f['t_legit']:.2f}", pfmt(f["t_legit"]),
                             f"{f['human']} ({f['human_share']:.1%})", f"{f['t_spam_ref']}{flag('t_spam')}",
                             f"{f['t_legit_ref']}{flag('t_legit')}", "yes" if f["separated"] else ""])
        t = res[m]["triage"]
        if "t_spam" in t:
            all_rows.append([m, f"{t['t_spam']:.2f}", f"{t['t_legit']:.2f}", f"{t['spam_auto']} ({t['spam_auto_share']:.1%})",
                             f"{t['legit_auto']} ({t['legit_auto_share']:.1%})", f"{t['human']} ({t['human_share']:.1%})"])
    mass_rows = []
    for m in order:
        k = res[m]["mass"]
        if not k["n"]:
            mass_rows.append([m, 0, "", "", "", "", "", "", k["verdict"], ""])
            continue
        mass_rows.append([m, k["n"], f"{k['min']:.4f}", f"{k['p01']:.4f}", f"{k['median']:.5f}", k["exactly_1"],
                          k["below_0_9"], k["wrong_below_0_9"], k["verdict"],
                          ", ".join(f"{t!r} {v:.2g}" for t, v in k["other_tokens"]) if k["exactly_1"] != k["n"] else ""])
    own_rows = [[m, p["tp"], p["fp"], p["fn"], p["tn"], fmt(p["recall"]), fmt(p["fa_rate"]), fmt(p["precision"])]
                for m, p in ((m, res[m]["own"]) for m in order)]
    dist_rows = [[m, *[f"{x:.1f}" for x in res[m]["q_spam"]], *[f"{x:.1f}" for x in res[m]["q_legit"]]] for m in order]
    legend2 = ('<div class="legend"><span><span class="key" style="background:var(--series-2)"></span>spam</span>'
               '<span><span class="key" style="background:var(--series-1)"></span>legitimate</span></div>')
    legend3 = ('<div class="legend"><span><span class="key" style="background:var(--series-1)"></span>certain legitimate</span>'
               '<span><span class="key" style="background:var(--context)"></span>human review</span>'
               '<span><span class="key" style="background:var(--series-2)"></span>certain spam</span></div>')
    legend_ctx = ('<div class="legend"><span><span class="key" style="background:var(--series-1)"></span>this model</span>'
                  '<span><span class="key" style="background:var(--context)"></span>the other models</span></div>')
    errs = "no errors" if not allow else f"at most {allow} error(s) on each side"
    body = f"""
<h1>RQ1: spam scores by model</h1>
<p class="sub">{any_r['spam']} spam and {any_r['legit']} legitimate tickets (valid answers of the first model;
{any_r['splits']['train']} train, {any_r['splits']['test']} test). Ranking, distributions and checks use all tickets,
since nothing is fitted there; the triage thresholds are set on {esc(fit)} and checked on {esc(check)}. Ground truth: labels.spam (spam tag or Spam group).
Each model's score is the log-odds log P(true) − log P(false) of its answer, from the token log-probabilities;
P(spam) = 1 / (1 + e<sup>−log-odds</sup>). Source: {esc(source)}.</p>

<h2>Triage: how many tickets each model can decide alone</h2>
<p>Two thresholds per model split the tickets into three groups. They are set on the <b>{esc(fit)}</b> tickets:
<b>certain spam</b> = scored above every legitimate {esc(fit)} ticket, <b>certain legitimate</b> = scored below every
spam {esc(fit)} ticket ({errs} there), <b>human review</b> = in between. Then they are applied to the
<b>{esc(check)}</b> tickets, which played no part in setting them: there, errors can occur. Sorted by the share left to
humans.</p>{legend3}
<div class="card">{chart_triage(res, order)}
{table(["model", "certain spam", "of them legitimate", "certain legitimate", "of them spam", "human review",
        "FP rate", "FP ≤95%", "FN rate", "FN ≤95%", "spam caught", "legitimate passed"], tri_rows)}
<p class="sub">On {esc(check)}. FP rate = legitimate tickets in "certain spam" (they would be closed) per legitimate
ticket; FN rate = spam tickets in "certain legitimate" (passed on) per spam ticket; each with its one-sided 95% upper
bound (Clopper–Pearson): with no errors in n tickets about 3/n. Spam caught, legitimate passed: the share of each class
decided correctly without a human.</p></div>
<div class="card"><h3>The thresholds, set on {esc(fit)}</h3>
{table(["model", "spam above (log-odds)", "P(spam)", "legitimate below (log-odds)", "P(spam)", f"human review on {fit}",
        "set by (legitimate)", "set by (spam)", "separated"], fit_rows)}
<p class="sub">Each threshold is the score of one ticket, named by its ref so its label can be checked; † its score is
a bound (the losing answer was not among the returned alternatives). Separated: the classes did not overlap on
{esc(fit)}, so one cut decides everything.</p></div>
<details><summary>For comparison: thresholds set on all tickets and applied to the same ({errs} by construction)</summary>
{table(["model", "spam above", "legitimate below", "certain spam", "certain legitimate", "human review"], all_rows)}
</details>

<h2>How well each model ranks spam above legitimate mail</h2>
<p>AUC = the probability that a randomly chosen spam ticket gets a higher score than a randomly chosen legitimate one,
ties counted half; it equals the area under the ROC curve. 0.5 = chance, 1 = every spam ticket above every
legitimate one. It depends only on the order of the scores, so log-odds and P(spam) give the same AUC. It sums up the
whole range; the triage above shows the extremes. With its 95% interval (DeLong).</p>
<div class="card">{chart_auc(res, order)}</div>
<div class="card">{table(["model", "valid", "AUC", "95% CI", f"ΔAUC vs {reference or '–'}", "AP", "Brier", "ECE",
                          "s/ticket"], summary_rows)}
<p class="sub">AP = average precision (area under the precision-recall curve; a random ranking scores the spam share,
{any_r['spam_share']:.2f}). Brier and ECE: how far P(spam) is from a real probability, lower is better.</p></div>

<h2>Distribution of the log-odds</h2>
<p>Share of each class per log-odds band of 4 (values beyond ±40 in the end bands); the solid line is log-odds 0, the
model's own answer, and the dashed lines are the triage thresholds set on {esc(fit)}. Log-odds 10 is P(spam) ≈ 0.99995; −10 is
≈ 0.00005.</p>{legend2}
{small_multiples(res, order, "dist")}
<details><summary>Table: percentiles of the log-odds</summary>
{table(["model", "spam p10", "p25", "median", "p75", "p90", "legit p10", "p25", "median", "p75", "p90"], dist_rows)}
</details>

<h2>ROC curves</h2>
<p>Recall against false-alarm rate as the threshold moves. The dot is the model's own answer (log-odds ≥ 0).</p>{legend_ctx}
{small_multiples(res, order, "roc")}

<h2>Precision-recall curves</h2>
<p>Precision against recall; the horizontal line is the spam share.</p>{legend_ctx}
{small_multiples(res, order, "pr")}

<h2>Calibration</h2>
<p>Spam share among tickets per P(spam) band of 0.1, against the mean P(spam) in the band. On the diagonal, P(spam) is
a real probability. Bands with tickets only.</p>
{small_multiples(res, order, "cal")}

<h2>Check: P(true) + P(false)</h2>
<p>The probability the two allowed answers got at the answer position. Exactly 1 everywhere: Ollama renormalises after
the schema, and the value says nothing. Close to 1: as expected. Lower: the model often wanted to write something
else; "other tokens" are the most likely other tokens (mean probability per ticket).</p>
<div class="card">{table(["model", "n", "min", "1%", "median", "= 1", "< 0.9", "wrong among < 0.9", "verdict",
                          "other tokens"], mass_rows)}</div>

<h2>The model's own answer</h2>
<div class="card">{table(["model", "TP", "FP", "FN", "TN", "recall", "FP rate", "precision"], own_rows)}</div>
"""
    path_.write_text(f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
                     f'content="width=device-width,initial-scale=1"><title>RQ1: spam scores by model</title>'
                     f'<style>{CSS}</style></head><body><div class="viz-root">{body}</div></body></html>\n')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preds", type=Path, help="predictions from spam_models.py run")
    ap.add_argument("--models", help="comma-separated models to include, in this order (default: as in the file)")
    ap.add_argument("--reference", default="llama3.1:8b", help="model for the paired AUC test (default %(default)s)")
    ap.add_argument("--fit", choices=["train", "test", "all"], default="train",
                    help="split the triage thresholds are set on (default %(default)s)")
    ap.add_argument("--check", choices=["train", "test", "all"], default="test",
                    help="split the thresholds are checked on (default %(default)s)")
    ap.add_argument("--allow", type=int, default=0, help="errors allowed on each side of the triage (default %(default)s)")
    ap.add_argument("--prompt-version", default="spam-v1", help="use predictions of this prompt version only")
    ap.add_argument("--score-version", default="logodds-v2",
                    help="use predictions of this score version only; 'any' for all (default %(default)s)")
    ap.add_argument("--html", type=Path)
    ap.add_argument("--csv-dir", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    models = load(args.preds, args.prompt_version, args.score_version)
    if args.models:
        wanted = [m.strip() for m in args.models.split(",") if m.strip()]
        models = {m: models[m] for m in wanted if m in models}
    ref = args.reference if args.reference in models else None
    res = evaluate(models, ref, args.allow, args.fit, args.check)
    if not res:
        raise SystemExit(f"no valid predictions of prompt version {args.prompt_version}, score version {args.score_version}")
    print_report(res, ref, args.allow, args.fit, args.check)
    if args.csv_dir:
        write_csv(res, args.csv_dir)
        print(f"\nCSV: {args.csv_dir}/")
    if args.html:
        write_html(res, ref, args.html, args.preds.name, args.allow, args.fit, args.check)
        print(f"HTML: {args.html}")
    if args.json:
        slim = {m: {k: v for k, v in r.items() if k not in ("roc", "pr")} for m, r in res.items()}
        args.json.write_text(json.dumps(slim, indent=2, default=lambda o: None) + "\n")
        print(f"JSON: {args.json}")


if __name__ == "__main__":
    main()
