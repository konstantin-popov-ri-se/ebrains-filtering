# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""RQ1: find tickets whose spam label is probably wrong, from the models' combined judgement.

    python3 label_check.py preds2.jsonl --out-dir label-check

Reads only the predictions file (spam_models.py run): per model and ticket the ref, split, spam
label (labels.spam) and log-odds. No ticket text, no Ollama, no network. Nothing is changed: the
output is a list of tickets to check by hand.

Method, per model:
  1. AUC on all tickets; weight = AUC - 0.5 (skill above chance).
  2. Calibration: Platt scaling maps the model's log-odds to a calibrated log-odds a * x + b, so all
     models share one scale (their raw log-odds differ greatly in spread). Cross-fitted: the tickets
     are split into --folds groups by ref, and each group is calibrated with a fit on the others,
     so a ticket's own label does not shape its own calibration.
Then per ticket: the weighted mean of the models' calibrated log-odds (over the models with a valid
answer). The mean is too cautious where the models' errors are partly independent, so it is
calibrated once more (Platt, cross-fitted the same way): that gives the combined log-odds and
P(spam | models) = sigmoid(combined). The estimated probability
that the label is wrong is 1 - P for tickets labelled spam, P for tickets labelled legitimate.

This is an estimate, not a strict probability: the calibration learns from the labels being
questioned, label noise included, so even a ticket the models are sure about keeps a small estimate
(about the share of wrong labels). Summing the estimates therefore overcounts; the number of tickets
above 0.5 is the better count of likely errors. The models also make correlated mistakes. The order
of the lists is the reliable part.

Output: two lists, sorted by the estimated probability of a wrong label, highest first:
  labelled spam, models say legitimate         (--out-dir: suspect_spam_labels.csv)
  labelled legitimate, models say spam          (--out-dir: suspect_legit_labels.csv)
with per ticket: ref, split, label, the estimate, the combined log-odds, how many models answered
and how many disagree with the label, and each model's calibrated P(spam). The console shows the
weights, how many tickets exceed 0.5 / 0.9 / 0.99, and the top --top of each list (refs only).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spam_report import auc_ci, load, pairs, sigmoid  # noqa: E402

CLIP = 30.0  # calibrated log-odds beyond this are clipped (P within 1e-13 of 0 or 1)


def fold_of(ref: str, k: int) -> int:
    """Stable fold of a ticket, the same for every model."""
    return int(hashlib.sha1(ref.encode()).hexdigest(), 16) % k


def platt(xs: list[tuple[float, bool]], l2: float = 1e-3) -> tuple[float, float]:
    """Fit P(spam) = sigmoid(a * x + b) by Newton's method with step halving and a small ridge.

    Fitted on standardised x (so the start a = 0 works however wide the log-odds are), converted back."""
    raw = [x for x, _ in xs]
    mu, sd = statistics.fmean(raw), (statistics.pstdev(raw) or 1.0)
    data = [((x - mu) / sd, float(y)) for x, y in xs]
    share = min(1 - 1e-6, max(1e-6, statistics.fmean(y for _, y in data)))
    a, b = 0.0, math.log(share / (1 - share))

    def loss(a: float, b: float) -> float:
        s = 0.0
        for x, y in data:
            z = a * x + b
            # log(1 + e^z) - y z, computed stably
            s += (z if z > 0 else 0.0) + math.log1p(math.exp(-abs(z))) - y * z
        return s / len(data) + l2 * a * a

    cur = loss(a, b)
    for _ in range(100):
        ga = gb = haa = hab = hbb = 0.0
        for x, y in data:
            p = sigmoid(a * x + b)
            r, w = p - y, p * (1 - p)
            ga, gb = ga + r * x, gb + r
            haa, hab, hbb = haa + w * x * x, hab + w * x, hbb + w
        n = len(data)
        ga, gb, haa, hab, hbb = ga / n + 2 * l2 * a, gb / n, haa / n + 2 * l2, hab / n, hbb / n + 1e-9
        det = haa * hbb - hab * hab
        if det <= 0:
            break
        da, db = (hbb * ga - hab * gb) / det, (haa * gb - hab * ga) / det
        step, new = 1.0, None
        while step > 1e-6:
            new = loss(a - step * da, b - step * db)
            if new <= cur:
                break
            step /= 2
        if new is None or new > cur:
            break
        a, b = a - step * da, b - step * db
        if cur - new < 1e-12:
            cur = new
            break
        cur = new
    return a / sd, b - a * mu / sd


def calibrate(data: list[tuple[float, bool, str]], folds: int) -> dict[str, float]:
    """ref -> calibrated log-odds, cross-fitted."""
    out: dict[str, float] = {}
    for k in range(folds):
        train = [(x, y) for x, y, ref in data if fold_of(ref, k=folds) != k]
        if not train or all(y for _, y in train) or not any(y for _, y in train):
            continue
        a, b = platt(train)
        for x, _, ref in data:
            if fold_of(ref, folds) == k:
                out[ref] = max(-CLIP, min(CLIP, a * x + b))
    return out


def combine(models: dict[str, dict[str, dict]], folds: int) -> tuple[dict, list[dict]]:
    info: dict[str, dict] = {}
    cal: dict[str, dict[str, float]] = {}
    for m, rows in models.items():
        data = pairs(rows)
        ci = auc_ci(data) if data else None
        if not ci or ci[0] <= 0.5:
            info[m] = {"auc": ci[0] if ci else None, "weight": 0.0, "n": len(data)}
            continue
        info[m] = {"auc": ci[0], "weight": ci[0] - 0.5, "n": len(data)}
        cal[m] = calibrate(data, folds)
    total = sum(v["weight"] for v in info.values())
    for v in info.values():
        v["weight_share"] = v["weight"] / total if total else 0.0
    labels: dict[str, tuple[bool, str]] = {}
    for rows in models.values():
        for ref, r in rows.items():
            labels.setdefault(ref, (bool(r["expected_spam"]), r.get("split") or "?"))
    tickets = []
    for ref, (y, split) in labels.items():
        zs = {m: c[ref] for m, c in cal.items() if ref in c}
        if not zs:
            continue
        w = sum(info[m]["weight"] for m in zs)
        z = sum(info[m]["weight"] * v for m, v in zs.items()) / w
        tickets.append({"ref": ref, "split": split, "y": y, "label": "spam" if y else "legitimate",
                        "mean_log_odds": z, "n_models": len(zs),
                        "n_disagree": sum((v < 0) if y else (v > 0) for v in zs.values()),
                        "per_model": {m: sigmoid(v) for m, v in zs.items()}})
    # the weighted mean is too cautious when the models' errors are partly independent: calibrate it
    # once more (cross-fitted the same way), so the final P(spam) matches how often such tickets are spam
    final = calibrate([(t["mean_log_odds"], t["y"], t["ref"]) for t in tickets], folds)
    for t in tickets:
        z = final.get(t["ref"], t["mean_log_odds"])
        p = sigmoid(z)
        t.update({"combined_log_odds": z, "p_spam": p, "p_wrong": 1 - p if t["y"] else p})
    return info, tickets


def write_list(path: Path, rows: list[dict], model_names: list[str]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rank", "ref", "split", "label", "p_label_wrong", "combined_log_odds", "n_models", "n_disagree",
                    *[f"p_spam {m}" for m in model_names]])
        for i, t in enumerate(rows, 1):
            w.writerow([i, t["ref"], t["split"], t["label"], f"{t['p_wrong']:.6g}", f"{t['combined_log_odds']:.4f}",
                        t["n_models"], t["n_disagree"],
                        *[f"{t['per_model'][m]:.6g}" if m in t["per_model"] else "" for m in model_names]])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preds", type=Path, help="predictions from spam_models.py run")
    ap.add_argument("--models", help="comma-separated models to use (default: all in the file)")
    ap.add_argument("--folds", type=int, default=5, help="cross-fitting folds for the calibration (default %(default)s)")
    ap.add_argument("--top", type=int, default=20, help="tickets per list on the console (default %(default)s)")
    ap.add_argument("--out-dir", type=Path, help="write suspect_spam_labels.csv and suspect_legit_labels.csv here")
    ap.add_argument("--prompt-version", default="spam-v1")
    ap.add_argument("--score-version", default="logodds-v2")
    args = ap.parse_args()

    models = load(args.preds, args.prompt_version, args.score_version)
    if args.models:
        wanted = [m.strip() for m in args.models.split(",") if m.strip()]
        models = {m: models[m] for m in wanted if m in models}
    if not models:
        raise SystemExit("no predictions of that prompt and score version")
    info, tickets = combine(models, args.folds)

    print("Models and weights (weight = AUC - 0.5; share = of the total weight)")
    print(f"   {'model':<22} {'tickets':>7} {'AUC':>6} {'weight':>7} {'share':>6}")
    for m, v in info.items():
        auc = f"{v['auc']:.3f}" if v["auc"] is not None else "-"
        print(f"   {m[:22]:<22} {v['n']:>7} {auc:>6} {v['weight']:>7.3f} {v['weight_share']:>6.1%}")

    lists = {
        "spam": ("labelled spam, the models say legitimate", "suspect_spam_labels.csv"),
        "legitimate": ("labelled legitimate, the models say spam", "suspect_legit_labels.csv"),
    }
    names = list(info)
    for label, (title, fname) in lists.items():
        rows = sorted((t for t in tickets if t["label"] == label),
                      key=lambda t: (-t["p_wrong"], -t["n_disagree"], t["ref"]))
        print(f"\n{title}: {len(rows)} tickets")
        for split in ("train", "test", None):
            sel = [t for t in rows if split is None or t["split"] == split]
            print(f"   {split or 'all':<6} {len(sel):>5} tickets; estimate > 0.5: {sum(t['p_wrong'] > 0.5 for t in sel):>4}, "
                  f"> 0.9: {sum(t['p_wrong'] > 0.9 for t in sel):>4}, > 0.99: {sum(t['p_wrong'] > 0.99 for t in sel):>4}")
        print(f"   {'rank':>4} {'ref':<20} {'split':<6} {'P(label wrong)':>14} {'log-odds':>9} {'disagree':>9}")
        for i, t in enumerate(rows[:args.top], 1):
            print(f"   {i:>4} {t['ref']:<20} {t['split']:<6} {t['p_wrong']:>14.4f} {t['combined_log_odds']:>9.2f} "
                  f"{t['n_disagree']:>4} of {t['n_models']:<2}")
        if args.out_dir:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            write_list(args.out_dir / fname, rows, names)
    if args.out_dir:
        print(f"\nCSV: {args.out_dir}/suspect_spam_labels.csv, {args.out_dir}/suspect_legit_labels.csv")
    print("\nThe estimates learn from the labels they question; the order is the reliable part, and the number"
          "\nabove 0.5 the better count of likely wrong labels."
          "\nCheck the tickets at the top of each list by hand. Nothing has been changed.")


if __name__ == "__main__":
    main()
