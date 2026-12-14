# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""RQ1: how much spam can be handled automatically without closing legitimate tickets?

    uv run eval/spam_tradeoff.py RELEASE/tickets.jsonl --scores spam-scores.jsonl
    uv run eval/spam_tradeoff.py out-api/tickets.jsonl --scores spam-scores.jsonl --curve-out curve.csv
    uv run eval/spam_tradeoff.py RELEASE/tickets.jsonl out-api/tickets.jsonl --scores s.jsonl   # both sources

Several tickets.jsonl may be given; records are joined by ref. Labels and split come from the first
file that has labels for a ticket, e-mail header features (parse_api.py) from any file. So the
mail+xlsx release (many legitimate tickets, no headers) and the API data (headers, few legitimate
tickets) can be evaluated together.

Systems, each a family of thresholds:
  rules            header rules from spam_header_baseline.py (fixed: one point each)
  llm              the model's spam score (eval/spam_llm_score.py) >= t
  llm | bulk       llm >= t, or the bulk-mail header rule fires
  llm + veto       llm >= t, but never a known contact (input.contact.prior_ticket_count > 0)
  llm | bulk + veto
Tickets without header features never fire a header rule; their share is printed.

Two operating points per system, chosen on --choose-on (default train) and reported on
--report-on (default test), so the threshold isn't tuned on the tickets it is judged on:
  auto-close   the highest recall with at most --close-fa false alarms (default 0)
  tag          the highest recall with a false-alarm rate at most --tag-fa-rate (default 0.02)
For each: recall, false alarms, and the one-sided 95% upper bound on the false-alarm rate
(Clopper-Pearson: with 0 false alarms in n legitimate tickets it is about 3/n). That bound, not the
observed zero, is what "without closing legitimate tickets" can promise.

Monthly projection: spam handled and legitimate tickets wrongly closed per month at each operating
point, using --spam-per-month and --legit-per-month, or the averages of the report split. The
data's spam share is a lower bound (deleted spam is missing) and the API data hides routed
legitimate tickets; prefer volumes from the helpdesk's own statistics.

Prints aggregates only. --curve-out writes the curves (threshold, TP, FP, FN, TN) as CSV, --json
everything as JSON; neither holds ticket data.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spam_header_baseline import RULES, auc, first_headers  # noqa: E402

BULK = "bulk mail (List-Unsubscribe, List-Id or Precedence bulk/list)"
SHOWN_RULES = [BULK, "SPF fail or softfail", "any authentication failure", "Reply-To domain differs from From"]


def binom_cdf(k: int, n: int, p: float) -> float:
    if p <= 0:
        return 1.0
    if p >= 1:
        return 0.0 if k < n else 1.0
    lp, lq = math.log(p), math.log1p(-p)
    return min(1.0, sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq)
                        for i in range(k + 1)))


def upper_bound(k: int, n: int, alpha: float = 0.05) -> float | None:
    """One-sided Clopper-Pearson upper bound for k events in n trials."""
    if n == 0:
        return None
    if k >= n:
        return 1.0
    lo, hi = k / n, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if binom_cdf(k, n, mid) > alpha else (lo, mid)
    return round(hi, 4)


def load(paths: list[Path]) -> dict[str, dict]:
    tickets: dict[str, dict] = {}
    for path in paths:
        for r in map(json.loads, path.open()):
            t = tickets.setdefault(r["ref"], {"ref": r["ref"], "labels": None, "split": None, "headers": None,
                                              "known_contact": False, "month": None})
            lab = r.get("labels")
            if lab and lab.get("spam") is not None and t["labels"] is None:
                t["labels"], t["split"] = lab, r.get("split")
                t["month"] = (r["input"].get("created_at") or "")[:7]
            t["headers"] = t["headers"] or first_headers(r)
            t["known_contact"] |= ((r["input"].get("contact") or {}).get("prior_ticket_count") or 0) > 0
    return {ref: t for ref, t in tickets.items()
            if t["labels"] and (t["labels"]["spam"] or t["labels"].get("label_final"))}


def counts(pairs: list[tuple[bool, bool]]) -> dict:
    tp = sum(p and y for p, y in pairs)
    fp = sum(p and not y for p, y in pairs)
    fn = sum(not p and y for p, y in pairs)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": len(pairs) - tp - fp - fn}


def describe(c: dict) -> dict:
    legit, spam = c["fp"] + c["tn"], c["tp"] + c["fn"]
    return {**c, "recall": round(c["tp"] / spam, 3) if spam else None,
            "precision": round(c["tp"] / (c["tp"] + c["fp"]), 3) if c["tp"] + c["fp"] else None,
            "fa_rate": round(c["fp"] / legit, 4) if legit else None,
            "fa_rate_upper95": upper_bound(c["fp"], legit)}


def systems(scores: dict[str, float]) -> dict[str, callable]:
    """name -> f(ticket, t) -> flagged. Fixed rules ignore t."""
    def rule(name):
        return lambda tk, t: bool(tk["headers"] and RULES[name](tk["headers"]))
    short = {BULK: "bulk-mail headers", "SPF fail or softfail": "SPF fail/softfail",
             "any authentication failure": "any SPF/DKIM/DMARC fail", "Reply-To domain differs from From": "Reply-To ≠ From"}
    out = {f"rule: {short.get(n, n)}": rule(n) for n in SHOWN_RULES}
    if scores:
        llm = lambda tk, t: scores.get(tk["ref"], -1) >= t  # noqa: E731
        bulk = rule(BULK)
        out["llm"] = llm
        out["llm | bulk"] = lambda tk, t: llm(tk, t) or bulk(tk, t)
        out["llm + veto"] = lambda tk, t: llm(tk, t) and not tk["known_contact"]
        out["llm | bulk + veto"] = lambda tk, t: (llm(tk, t) or bulk(tk, t)) and not tk["known_contact"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tickets", type=Path, nargs="+", help="one or more tickets.jsonl (joined by ref)")
    ap.add_argument("--scores", type=Path, help="spam scores from eval/spam_llm_score.py")
    ap.add_argument("--model", help="which model's scores, if the file holds several (default: the first)")
    ap.add_argument("--choose-on", choices=["train", "test", "all"], default="train")
    ap.add_argument("--report-on", choices=["train", "test", "all"], default="test")
    ap.add_argument("--close-fa", type=int, default=0, help="false alarms allowed for auto-close (default 0)")
    ap.add_argument("--tag-fa-rate", type=float, default=0.02, help="false-alarm rate allowed for tagging")
    ap.add_argument("--spam-per-month", type=float)
    ap.add_argument("--legit-per-month", type=float)
    ap.add_argument("--curve-out", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    tickets = load(args.tickets)
    scores: dict[str, float] = {}
    if args.scores:
        rows = list(map(json.loads, args.scores.open()))
        model = args.model or (rows[0]["model"] if rows else None)
        scores = {r["ref"]: r["p_spam"] for r in rows if r.get("model") == model}
        print(f"LLM scores: {len(scores)} tickets, model {model}")
        tickets = {ref: t for ref, t in tickets.items() if ref in scores}
    by_split = lambda s: [t for t in tickets.values() if s == "all" or t["split"] == s]  # noqa: E731
    choose, report = by_split(args.choose_on), by_split(args.report_on)

    out: dict = {"choose_on": args.choose_on, "report_on": args.report_on, "coverage": {}}
    print("\n1. coverage")
    for name, ts in ((args.choose_on, choose), (args.report_on, report)):
        spam = sum(t["labels"]["spam"] for t in ts)
        hdr = [t for t in ts if t["headers"]]
        cov = {"tickets": len(ts), "spam": spam, "legit": len(ts) - spam,
               "with_headers": len(hdr), "with_headers_legit": sum(not t["labels"]["spam"] for t in hdr),
               "known_contact_legit": sum(t["known_contact"] and not t["labels"]["spam"] for t in ts),
               "known_contact_spam": sum(t["known_contact"] and t["labels"]["spam"] for t in ts)}
        out["coverage"][name] = cov
        print(f"   {name:<5}: {cov['tickets']} tickets ({spam} spam, {cov['legit']} legitimate); with header "
              f"features {cov['with_headers']} ({cov['with_headers_legit']} legitimate); known contacts: "
              f"{cov['known_contact_legit']} legitimate, {cov['known_contact_spam']} spam")
        if cov["legit"] < 30:
            print(f"   WARNING: {cov['legit']} legitimate tickets in {name}: false-alarm rates are very uncertain")
    if args.choose_on == args.report_on:
        print("   NOTE: thresholds are chosen and reported on the same tickets: optimistic")
    if scores:
        for name, ts in ((args.choose_on, choose), (args.report_on, report)):
            a = auc([(scores[t["ref"]], bool(t["labels"]["spam"])) for t in ts])
            print(f"   LLM score AUC ({name}): {a}")
            out.setdefault("llm_auc", {})[name] = a

    syst = systems(scores)
    thresholds = sorted({round(s, 4) for s in scores.values()} | {1.01}) if scores else [0.5]

    def evaluate(f, ts, t):
        return describe(counts([(f(tk, t), bool(tk["labels"]["spam"])) for tk in ts]))

    months = len({t["month"] for t in report if t["month"]}) or 1
    spam_pm = args.spam_per_month or sum(t["labels"]["spam"] for t in report) / months
    legit_pm = args.legit_per_month or sum(not t["labels"]["spam"] for t in report) / months
    src = "given" if args.spam_per_month and args.legit_per_month else f"report split average over {months} months"
    print(f"\n2. operating points: threshold chosen on {args.choose_on}, reported on {args.report_on}")
    print(f"   monthly volumes ({src}): {spam_pm:.0f} spam, {legit_pm:.0f} legitimate")
    hdr = (f"   {'system':<36} {'point':<10} {'thr':>5} {'TP':>5} {'FP':>4} {'recall':>7} {'precision':>9} "
           f"{'FA rate':>8} {'FA ≤95%':>8} {'spam/mo':>8} {'legit closed/mo (≤95%)':>23}")
    print(hdr)
    out["operating_points"], curves = {}, []
    for name, f in syst.items():
        fixed = name.startswith("rule:")
        grid = [0.5] if fixed else thresholds
        chosen_curve = [(t, evaluate(f, choose, t)) for t in grid]
        if not fixed:
            curves += [{"system": name, "split": args.choose_on, "threshold": t, **{k: c[k] for k in ("tp", "fp", "fn", "tn")}}
                       for t, c in chosen_curve]
            curves += [{"system": name, "split": args.report_on, "threshold": t,
                        **{k: c[k] for k in ("tp", "fp", "fn", "tn")}} for t, c in
                       ((t, evaluate(f, report, t)) for t in grid)] if args.report_on != args.choose_on else []
        points = {}
        for point, ok in (("auto-close", lambda c: c["fp"] <= args.close_fa),
                          ("tag", lambda c: (c["fa_rate"] or 0) <= args.tag_fa_rate)):
            feasible = [(t, c) for t, c in chosen_curve if ok(c)]
            if not feasible:
                points[point] = None
                print(f"   {name:<36} {point:<10} (no threshold meets the target on {args.choose_on})")
                continue
            t, _ = max(feasible, key=lambda tc: (tc[1]["tp"], tc[0]))  # ties: the safer, higher threshold
            c = evaluate(f, report, t)
            proj = {"spam_handled_per_month": round((c["recall"] or 0) * spam_pm, 1),
                    "legit_closed_per_month": round((c["fa_rate"] or 0) * legit_pm, 2),
                    "legit_closed_per_month_upper95": round((c["fa_rate_upper95"] or 0) * legit_pm, 2)}
            points[point] = {"threshold": None if fixed else t, **c, **proj}
            fmt = lambda v: "-" if v is None else v  # noqa: E731
            print(f"   {name:<36} {point:<10} {'-' if fixed else f'{t:.2f}':>5} {c['tp']:>5} {c['fp']:>4} "
                  f"{fmt(c['recall']):>7} {fmt(c['precision']):>9} {fmt(c['fa_rate']):>8} "
                  f"{fmt(c['fa_rate_upper95']):>8} {proj['spam_handled_per_month']:>8} "
                  f"{proj['legit_closed_per_month']:>8} ({proj['legit_closed_per_month_upper95']})")
            if fixed:
                break  # a fixed rule has one point; it serves both purposes
        out["operating_points"][name] = points

    if scores:
        print(f"\n3. llm curve on {args.report_on} (selected thresholds)")
        print(f"   {'thr':>5} {'TP':>5} {'FP':>4} {'recall':>7} {'FA rate':>8} {'FA ≤95%':>8}")
        for t in (0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999):
            c = evaluate(syst["llm"], report, t)
            print(f"   {t:>5} {c['tp']:>5} {c['fp']:>4} {c['recall'] if c['recall'] is not None else '-':>7} "
                  f"{c['fa_rate'] if c['fa_rate'] is not None else '-':>8} {c['fa_rate_upper95'] or '-':>8}")

    # what the false alarms are, at the auto-close point of the best llm system (no content)
    fa_kinds: collections.Counter = collections.Counter()
    best = max((n for n in out["operating_points"] if not n.startswith("rule:")),
               key=lambda n: ((out["operating_points"][n].get("auto-close") or {}).get("tp", -1)), default=None)
    if best and out["operating_points"][best].get("auto-close"):
        t = out["operating_points"][best]["auto-close"]["threshold"]
        for tk in report:
            if syst[best](tk, t) and not tk["labels"]["spam"]:
                fa_kinds[tk["labels"].get("destination") or "?"] += 1
        if fa_kinds:
            print(f"\n4. false alarms at the auto-close point of '{best}' on {args.report_on}, by final group: "
                  + ", ".join(f"{g} {n}" for g, n in fa_kinds.most_common()))
        out["false_alarms_by_group"] = dict(fa_kinds)

    if args.curve_out:
        with args.curve_out.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["system", "split", "threshold", "tp", "fp", "fn", "tn"])
            w.writeheader()
            w.writerows(curves)
        print(f"\ncurves: {args.curve_out}")
    if args.json:
        args.json.write_text(json.dumps(out, indent=2) + "\n")
        print(f"results: {args.json}")


if __name__ == "__main__":
    main()
