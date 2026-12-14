# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Compare the models' group routing (from group_models.py) and present the results.

    python3 group_report.py preds.jsonl --html report.html --md summary.md --csv-dir csv --json results.json
    python3 group_report.py preds.jsonl --target 0.95 --fit train --check test --roles ROLES

Reads only the predictions file: per model and ticket the ref, split, expected group (labels.
destination), the model's answer and the group probabilities group_models.py derived from the
token log-probabilities. No ticket text, no Ollama, no network. When a ticket was routed more than
once, the latest prediction counts. Only rows of one prompt version, groups file and variant are
compared (default: those of the latest row; --groups-sha / --variant to choose).

Paired comparison: every model is scored on the tickets that all compared models were given
(--models to choose; a model that hasn't finished narrows the set, its coverage is printed).
Invalid answers count as wrong and are also counted on their own.

Per model:
  accuracy      share routed to the labelled group, 95% Wilson interval
  macro recall  mean recall over groups with at least --min-group tickets (every group weighs the
                same; the "validate an institution" form can't dominate), and macro F1
  templates     accuracy on tickets whose subject occurs at least --template-min times (forms) and
                on the rest (free text), from the subject hashes
  roles         accuracy per group role (frontline support manual; README-data-issues.md):
                topic, frontline (Routing), fallback (Operations), parking (Security and CERT),
                unowned (Simulation, Other inquiries, Share data, models and software). A label in a
                non-topic group says where a ticket ended up, not necessarily where it belongs.
                --roles FILE ("Group name: role" per line) overrides.
  top-2         labelled group is the answer or the runner-up (from the probabilities)
  to Spam       legitimate tickets the model sent to Spam
  confidence    p_chosen, the model's probability for its answer: AUC for telling right from wrong
                answers, expected calibration error (10 bins)
  auto-route    the lowest p_chosen threshold whose tickets above it reach --target accuracy on
                --fit (default train), applied to --check (test): share routed automatically
                (coverage) and their accuracy with its 95% interval. The rest goes to a person.
  McNemar       exact paired test of each model against the most accurate one
  speed         median and 90th-percentile seconds per ticket; GPU share
Baseline: every ticket to the most frequent group on --fit (majority).
Also per group (support, recall and precision per model) and the most frequent confusions.

Outputs: console summary; --csv-dir: summary.csv, per_group.csv, roles.csv, confusions.csv,
confusion_<model>.csv; --json; --md: a readable summary (tables and automatic observations) to
start the findings document from; --html: one self-contained page with tables and charts, light and
dark. All outputs hold aggregates, group names, model names and counts only (no refs).
"""

from __future__ import annotations

import argparse
import collections
import csv
import html
import json
import math
import re
import statistics
import sys
from pathlib import Path

DEFAULT_ROLES = {"routing": "frontline", "operations": "fallback", "security and cert": "parking",
                 "simulation": "unowned", "other inquiries": "unowned", "share data, models and software": "unowned"}
ROLE_ORDER = ["topic", "frontline", "fallback", "parking", "unowned"]


# ---- data ---------------------------------------------------------------------------------------
def load(path: Path, groups_sha: str | None = None, variant: str | None = None,
         prompt_version: str | None = None) -> tuple[dict[str, dict[str, dict]], dict]:
    """model -> ref -> latest row, for one (prompt version, groups file, variant); and that key."""
    rows = [json.loads(line) for line in path.open() if line.strip()]
    if not rows:
        sys.exit(f"{path}: no predictions")
    last = rows[-1]
    key = {"prompt_version": prompt_version or last.get("prompt_version"),
           "groups_sha": groups_sha or last.get("groups_sha"), "variant": variant or last.get("variant")}
    other = collections.Counter((r.get("prompt_version"), r.get("groups_sha"), r.get("variant")) for r in rows
                                if (r.get("prompt_version"), r.get("groups_sha"), r.get("variant")) != tuple(key.values()))
    models: dict[str, dict[str, dict]] = {}
    for r in rows:
        if (r.get("prompt_version"), r.get("groups_sha"), r.get("variant")) == tuple(key.values()):
            models.setdefault(r["model"], {})[r["ref"]] = r
    key["other_versions"] = {" / ".join(map(str, k)): n for k, n in other.items()}
    return models, key


def read_roles(path: Path | None) -> dict[str, str]:
    if not path:
        return dict(DEFAULT_ROLES)
    roles = {}
    for line in path.read_text().splitlines():
        if line.strip() and not line.lstrip().startswith("#") and ":" in line:
            g, role = line.rsplit(":", 1)
            if role.strip() not in ROLE_ORDER:
                sys.exit(f"unknown role {role.strip()!r} for {g.strip()!r}; use one of {', '.join(ROLE_ORDER)}")
            roles[g.strip().lower()] = role.strip()
    return roles


# ---- statistics ---------------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value: b, c = tickets only one of the two systems got right."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def auc(scored: list[tuple[float, bool]]) -> float | None:
    pos = sum(y for _, y in scored)
    neg = len(scored) - pos
    if not pos or not neg:
        return None
    ranked = sorted(scored, key=lambda x: x[0])
    rank_sum, i = 0.0, 0
    while i < len(ranked):
        j = i
        while j < len(ranked) and ranked[j][0] == ranked[i][0]:
            j += 1
        rank_sum += (i + j + 1) / 2 * sum(y for _, y in ranked[i:j])
        i = j
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def ece(scored: list[tuple[float, bool]], bins: int = 10) -> float | None:
    if not scored:
        return None
    total = 0.0
    for b in range(bins):
        xs = [(p, y) for p, y in scored if (b / bins <= p < (b + 1) / bins) or (b == bins - 1 and p >= 1)]
        if xs:
            total += len(xs) * abs(statistics.mean(p for p, _ in xs) - statistics.mean(y for _, y in xs))
    return total / len(scored)


def pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def per_group_stats(pairs: list[tuple[str, str | None]]) -> dict[str, dict]:
    """group -> support, tp, predicted, recall, precision, f1 (pairs: expected, predicted)."""
    sup = collections.Counter(e for e, _ in pairs)
    pred = collections.Counter(p for _, p in pairs if p is not None)
    tp = collections.Counter(e for e, p in pairs if e == p)
    out = {}
    for g in set(sup) | set(pred):
        r = tp[g] / sup[g] if sup[g] else None
        p = tp[g] / pred[g] if pred[g] else None
        out[g] = {"support": sup[g], "tp": tp[g], "predicted": pred[g], "recall": r, "precision": p,
                  "f1": 2 * p * r / (p + r) if p and r else (0.0 if sup[g] else None)}
    return out


def auto_route(fit: list[tuple[float, bool]], check: list[tuple[float, bool]], target: float) -> dict:
    """Lowest threshold t on p_chosen with accuracy >= target among fit tickets with p >= t."""
    thr = None
    srt = sorted(fit, key=lambda x: -x[0])
    right = 0
    for i, (p, y) in enumerate(srt, 1):
        right += y
        nxt = srt[i][0] if i < len(srt) else None
        if nxt == p:
            continue  # thresholds only between distinct values
        if right / i >= target:
            thr = p
    res: dict = {"threshold": thr}
    for name, data in (("fit", fit), ("check", check)):
        sel = [y for p, y in data if thr is not None and p >= thr]
        k = sum(sel)
        res[name] = {"n": len(data), "routed": len(sel), "coverage": len(sel) / len(data) if data else None,
                     "correct": k, "accuracy": k / len(sel) if sel else None, "ci": wilson(k, len(sel))}
    return res


# ---- evaluation ---------------------------------------------------------------------------------
def evaluate(models: dict[str, dict[str, dict]], roles: dict[str, str], min_group: int, template_min: int,
             target: float, fit: str, check: str) -> dict:
    names = list(models)
    refs = set.intersection(*(set(m) for m in models.values())) if models else set()
    any_model = models[names[0]] if names else {}
    exp = {r: any_model[r]["expected_group"] for r in refs}
    split = {r: any_model[r].get("split") for r in refs}
    subj = collections.Counter(any_model[r].get("subject_hash") for r in refs)
    template = {r: subj[any_model[r].get("subject_hash")] >= template_min for r in refs}
    role = {r: roles.get(exp[r].lower(), "topic") for r in refs}
    fit_groups = collections.Counter(exp[r] for r in refs if split[r] == fit) or collections.Counter(exp.values())
    majority = fit_groups.most_common(1)[0][0] if fit_groups else None
    big = {g for g, n in collections.Counter(exp.values()).items() if n >= min_group}
    splits = [s for s in sorted({s for s in split.values() if s}) if s] + ["all"]

    res: dict = {"n_tickets": len(refs), "models": {}, "coverage": {m: len(models[m]) for m in names},
                 "groups": collections.Counter(exp.values()).most_common(), "majority": majority,
                 "macro_groups": sorted(big), "splits": splits,
                 "templates": {"tickets": sum(template.values()), "subjects": sum(1 for n in subj.values() if n >= template_min)},
                 "roles_in_data": {k: sum(1 for r in refs if role[r] == k) for k in ROLE_ORDER}}
    res["unmapped_note"] = "groups not in the roles map count as topic groups"

    def score(rows: dict[str, dict], sel: list[str]) -> dict:
        ok = [rows[r]["pred_group"] == exp[r] for r in sel]
        k, n = sum(ok), len(sel)
        pg = per_group_stats([(exp[r], rows[r]["pred_group"]) for r in sel])
        mg = [pg[g] for g in big if g in pg and pg[g]["support"]]
        return {"n": n, "correct": k, "accuracy": k / n if n else None, "ci": wilson(k, n),
                "macro_recall": statistics.mean(x["recall"] for x in mg) if mg else None,
                "macro_f1": statistics.mean(x["f1"] or 0.0 for x in mg) if mg else None}

    for m in names:
        rows = models[m]
        allr = sorted(refs)
        out = {s: score(rows, [r for r in allr if s == "all" or split[r] == s]) for s in splits}
        a = out["all"]
        a["invalid"] = sum(rows[r]["pred_group"] is None for r in allr)
        a["to_spam"] = sum(rows[r]["pred_group"] == "Spam" for r in allr)
        a["template_acc"] = score(rows, [r for r in allr if template[r]])
        a["free_text_acc"] = score(rows, [r for r in allr if not template[r]])
        a["roles"] = {k: score(rows, [r for r in allr if role[r] == k]) for k in ROLE_ORDER}
        withp = [r for r in allr if rows[r].get("probs")]
        a["top2"] = score({r: {"pred_group": exp[r] if exp[r] in (rows[r]["pred_group"], rows[r].get("runner_up"))
                               else rows[r]["pred_group"]} for r in withp}, withp) if withp else None
        conf = [(rows[r]["p_chosen"], rows[r]["pred_group"] == exp[r]) for r in allr if rows[r].get("p_chosen") is not None]
        a["with_confidence"] = len(conf)
        a["confidence_auc"] = auc(conf)
        a["ece"] = ece(conf)
        masses = [rows[r]["p_mass"] for r in allr if rows[r].get("p_mass") is not None]
        a["p_mass_median"] = statistics.median(masses) if masses else None
        fitd = [(rows[r]["p_chosen"], rows[r]["pred_group"] == exp[r]) for r in allr
                if split[r] == fit and rows[r].get("p_chosen") is not None]
        chkd = [(rows[r]["p_chosen"], rows[r]["pred_group"] == exp[r]) for r in allr
                if split[r] == check and rows[r].get("p_chosen") is not None]
        a["auto_route"] = auto_route(fitd, chkd, target) if fitd and chkd else None
        lat = [rows[r]["latency_s"] for r in allr if rows[r].get("latency_s") is not None]
        a["latency_median"] = statistics.median(lat) if lat else None
        a["latency_p90"] = pct(lat, 0.9)
        a["gpu_share"] = next((rows[r].get("gpu_share") for r in allr if rows[r].get("gpu_share") is not None), None)
        a["per_group"] = per_group_stats([(exp[r], rows[r]["pred_group"]) for r in allr])
        a["confusions"] = collections.Counter((exp[r], rows[r]["pred_group"] or "(invalid)") for r in allr
                                              if rows[r]["pred_group"] != exp[r]).most_common()
        res["models"][m] = out

    if names and refs:
        best = max(names, key=lambda m: (res["models"][m]["all"]["accuracy"] or 0))
        res["best"] = best
        for m in names:
            b = sum(models[m][r]["pred_group"] == exp[r] and models[best][r]["pred_group"] != exp[r] for r in refs)
            c = sum(models[m][r]["pred_group"] != exp[r] and models[best][r]["pred_group"] == exp[r] for r in refs)
            res["models"][m]["all"]["vs_best"] = {"only_this": b, "only_best": c, "p": mcnemar_p(b, c)}
        res["baseline"] = {s: (lambda sel: {"n": len(sel), "correct": sum(exp[r] == majority for r in sel),
                                            "accuracy": sum(exp[r] == majority for r in sel) / len(sel) if sel else None})(
                               [r for r in refs if s == "all" or split[r] == s]) for s in splits}
        res["agreement_all"] = sum(len({models[m][r]["pred_group"] for m in names}) == 1 for r in refs)
        res["nobody_right"] = sum(all(models[m][r]["pred_group"] != exp[r] for m in names) for r in refs)
    return res


# ---- console ------------------------------------------------------------------------------------
def fmt(v, d: int = 3) -> str:
    if v is None:
        return "-"
    return f"{v:.{d}f}" if isinstance(v, float) else str(v)


def pc(v, d: int = 1) -> str:
    return "-" if v is None else f"{100 * v:.{d}f}%"


def ci_s(ci) -> str:
    return "-" if not ci else f"{100 * ci[0]:.0f}–{100 * ci[1]:.0f}%"


def order(res: dict) -> list[str]:
    return sorted(res["models"], key=lambda m: -(res["models"][m]["all"]["accuracy"] or 0))


def print_report(res: dict, key: dict, target: float, fit: str, check: str) -> None:
    print(f"prompt {key['prompt_version']}, groups file {key['groups_sha']}, {key['variant']}")
    if key["other_versions"]:
        print("   other versions in the file, not compared: " + "; ".join(f"{k} ({n})" for k, n in key["other_versions"].items()))
    print(f"1. tickets: {res['n_tickets']} legitimate tickets routed by every model "
          f"(rows per model: " + ", ".join(f"{m} {n}" for m, n in res["coverage"].items()) + ")")
    print(f"   form templates (subject seen ≥ template-min times): {res['templates']['tickets']} tickets, "
          f"{res['templates']['subjects']} subjects; roles: " + ", ".join(f"{k} {v}" for k, v in res["roles_in_data"].items()))
    print("   groups: " + ", ".join(f"{g} {n}" for g, n in res["groups"]))
    if not res["models"]:
        return
    bl = res["baseline"]["all"]
    print(f"\n2. accuracy (all splits; invalid answers count as wrong); majority baseline "
          f"({res['majority']}): {pc(bl['accuracy'])}")
    print(f"   {'model':<22} {'n':>5} {'acc':>7} {'95% CI':>9} {'macroR':>7} {'macroF1':>7} {'forms':>7} {'free':>7} "
          f"{'top-2':>7} {'Spam':>5} {'inv':>4} {'p vs best':>9} {'s/tkt':>6} {'GPU':>4}")
    for m in order(res):
        a = res["models"][m]["all"]
        print(f"   {m[:22]:<22} {a['n']:>5} {pc(a['accuracy']):>7} {ci_s(a['ci']):>9} {pc(a['macro_recall']):>7} "
              f"{pc(a['macro_f1']):>7} {pc(a['template_acc']['accuracy']):>7} {pc(a['free_text_acc']['accuracy']):>7} "
              f"{pc((a['top2'] or {}).get('accuracy')):>7} {a['to_spam']:>5} {a['invalid']:>4} "
              f"{fmt(a['vs_best']['p'], 3) if m != res['best'] else 'best':>9} {fmt(a['latency_median'], 2):>6} "
              f"{fmt(a['gpu_share'], 2):>4}")
    print(f"   macro over {len(res['macro_groups'])} groups with enough tickets; p vs best = exact McNemar")

    print("\n3. accuracy by split")
    for m in order(res):
        print(f"   {m[:22]:<22} " + "  ".join(f"{s} {pc(res['models'][m][s]['accuracy'])} (n {res['models'][m][s]['n']})"
                                            for s in res["splits"] if s != "all"))

    print("\n4. accuracy by group role")
    print(f"   {'model':<22} " + " ".join(f"{k:>10}" for k in ROLE_ORDER))
    for m in order(res):
        ro = res["models"][m]["all"]["roles"]
        print(f"   {m[:22]:<22} " + " ".join(f"{pc(ro[k]['accuracy']):>10}" for k in ROLE_ORDER))

    print(f"\n5. confidence and auto-route (threshold for {pc(target, 0)} accuracy on {fit}, applied to {check})")
    print(f"   {'model':<22} {'with p':>6} {'AUC':>6} {'ECE':>6} {'p_mass':>6} {'thr':>7} {'coverage':>9} {'acc':>7} {'95% CI':>9}")
    for m in order(res):
        a = res["models"][m]["all"]
        ar = a["auto_route"] or {}
        ch = ar.get("check") or {}
        print(f"   {m[:22]:<22} {a['with_confidence']:>6} {fmt(a['confidence_auc'], 3):>6} {fmt(a['ece'], 3):>6} "
              f"{fmt(a['p_mass_median'], 3):>6} {fmt(ar.get('threshold'), 4):>7} {pc(ch.get('coverage')):>9} "
              f"{pc(ch.get('accuracy')):>7} {ci_s(ch.get('ci')):>9}")

    print("\n6. recall per group (support = tickets)")
    groups = [g for g, _ in res["groups"]]
    ms = order(res)
    print(f"   {'group':<34} {'n':>5} " + " ".join(f"{m[:10]:>10}" for m in ms))
    for g in groups:
        n = res["models"][ms[0]]["all"]["per_group"][g]["support"]
        print(f"   {g[:34]:<34} {n:>5} " + " ".join(f"{pc(res['models'][m]['all']['per_group'][g]['recall'], 0):>10}" for m in ms))

    print("\n7. most frequent confusions (labelled → answered)")
    for m in ms:
        print(f"   {m}: " + "; ".join(f"{e} → {p} {n}" for (e, p), n in res["models"][m]["all"]["confusions"][:5]))
    print(f"\n   all models agree on {res['agreement_all']} of {res['n_tickets']} tickets; "
          f"no model gets {res['nobody_right']} right")


# ---- csv / json ---------------------------------------------------------------------------------
def write_csv(res: dict, d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    ms = order(res)
    with (d / "summary.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "n", "correct", "accuracy", "ci_low", "ci_high", "macro_recall", "macro_f1",
                    "template_accuracy", "free_text_accuracy", "top2_accuracy", "to_spam", "invalid", "mcnemar_p_vs_best",
                    "confidence_auc", "ece", "auto_threshold", "auto_coverage_check", "auto_accuracy_check",
                    "latency_median_s", "latency_p90_s", "gpu_share"])
        for m in ms:
            a = res["models"][m]["all"]
            ar = a["auto_route"] or {}
            w.writerow([m, a["n"], a["correct"], a["accuracy"], *(a["ci"] or (None, None)), a["macro_recall"],
                        a["macro_f1"], a["template_acc"]["accuracy"], a["free_text_acc"]["accuracy"],
                        (a["top2"] or {}).get("accuracy"), a["to_spam"], a["invalid"], a["vs_best"]["p"],
                        a["confidence_auc"], a["ece"], ar.get("threshold"), (ar.get("check") or {}).get("coverage"),
                        (ar.get("check") or {}).get("accuracy"), a["latency_median"], a["latency_p90"], a["gpu_share"]])
    with (d / "per_group.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "model", "support", "predicted", "correct", "recall", "precision", "f1"])
        for m in ms:
            for g, s in sorted(res["models"][m]["all"]["per_group"].items()):
                w.writerow([g, m, s["support"], s["predicted"], s["tp"], s["recall"], s["precision"], s["f1"]])
    with (d / "roles.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "role", "n", "correct", "accuracy"])
        for m in ms:
            for k, s in res["models"][m]["all"]["roles"].items():
                w.writerow([m, k, s["n"], s["correct"], s["accuracy"]])
    with (d / "confusions.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "expected", "answered", "tickets"])
        for m in ms:
            for (e, p), n in res["models"][m]["all"]["confusions"]:
                w.writerow([m, e, p, n])
    for m in ms:
        pairs = res["models"][m]["all"]["confusions"]
        per = res["models"][m]["all"]["per_group"]
        gs = sorted(per)
        cells = collections.Counter({(e, p): n for (e, p), n in pairs})
        for g in gs:
            cells[(g, g)] = per[g]["tp"]
        cols = gs + (["(invalid)"] if any(p == "(invalid)" for (_, p) in cells) else [])
        with (d / f"confusion_{re.sub(r'[^A-Za-z0-9._-]+', '_', m)}.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["expected \\ answered", *cols])
            for e in gs:
                if per[e]["support"]:
                    w.writerow([e, *(cells[(e, p)] for p in cols)])


def jsonable(o):
    if isinstance(o, dict):
        return {(" → ".join(k) if isinstance(k, tuple) else k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, float):
        return round(o, 5)
    return o


# ---- markdown -----------------------------------------------------------------------------------
def md_table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(headers))) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def observations(res: dict, target: float, check: str) -> list[str]:
    ms = order(res)
    if not ms:
        return []
    best, obs = ms[0], []
    a = res["models"][best]["all"]
    tied = [m for m in ms[1:] if res["models"][m]["all"]["vs_best"]["p"] >= 0.05]
    obs.append(f"Most accurate: **{best}**, {pc(a['accuracy'])} (95% CI {ci_s(a['ci'])}) on {a['n']} tickets; "
               f"majority baseline {pc(res['baseline']['all']['accuracy'])}. "
               + (f"Not significantly different from it (McNemar p ≥ 0.05): {', '.join(tied)}." if tied
                  else "Every other model is significantly less accurate (McNemar p < 0.05)."))
    bm = max(ms, key=lambda m: res["models"][m]["all"]["macro_recall"] or 0)
    obs.append(f"Highest macro recall (every group weighs the same): **{bm}**, "
               f"{pc(res['models'][bm]['all']['macro_recall'])}" + (" (the same model)." if bm == best else "."))
    t = res["templates"]
    if t["tickets"]:
        obs.append(f"{t['tickets']} of {res['n_tickets']} tickets are form templates. On free text, {best} reaches "
                   f"{pc(a['free_text_acc']['accuracy'])}, on forms {pc(a['template_acc']['accuracy'])}.")
    ro = a["roles"]
    weak = [k for k in ROLE_ORDER[1:] if ro[k]["n"] and (ro[k]["accuracy"] or 0) < (ro["topic"]["accuracy"] or 0) - 0.15]
    if ro["topic"]["n"]:
        obs.append(f"{best} on topic groups: {pc(ro['topic']['accuracy'])} (n {ro['topic']['n']})"
                   + ("; much lower on " + ", ".join(f"{k} {pc(ro[k]['accuracy'])} (n {ro[k]['n']})" for k in weak)
                      + " — labels there say who handled the ticket, not necessarily what it is about." if weak else "."))
    fast = min(ms, key=lambda m: res["models"][m]["all"]["latency_median"] or 1e9)
    obs.append(f"Fastest: {fast}, {fmt(res['models'][fast]['all']['latency_median'], 2)} s per ticket (median)"
               + ("." if fast == best else f"; {best}: {fmt(a['latency_median'], 2)} s."))
    ar = [(m, res["models"][m]["all"]["auto_route"]) for m in ms if res["models"][m]["all"]["auto_route"]]
    ar = [(m, x) for m, x in ar if x["check"]["coverage"] is not None and x["threshold"] is not None]
    if ar:
        m, x = max(ar, key=lambda mx: mx[1]["check"]["coverage"])
        obs.append(f"Auto-routing at {pc(target, 0)} target accuracy: {m} would route {pc(x['check']['coverage'])} of "
                   f"{check} tickets automatically, {pc(x['check']['accuracy'])} of them correctly (CI {ci_s(x['check']['ci'])}).")
    obs.append(f"All models agree on {res['agreement_all']} of {res['n_tickets']} tickets"
               + (f"; {res['nobody_right']} tickets no model routes to their labelled group (candidates for a label "
                  "review or a clearer group description)." if res["nobody_right"] else "."))
    spam = [(m, res["models"][m]["all"]["to_spam"]) for m in ms if res["models"][m]["all"]["to_spam"]]
    if spam:
        obs.append("Legitimate tickets sent to Spam: " + ", ".join(f"{m} {n}" for m, n in spam) + ".")
    return obs


def write_md(res: dict, key: dict, path: Path, source: str, target: float, fit: str, check: str) -> None:
    ms = order(res)
    L = ["# Ticket routing by local models: results", "",
         f"Source: `{source}`; prompt {key['prompt_version']}, groups file {key['groups_sha']}, {key['variant']}. "
         f"{res['n_tickets']} legitimate, closed tickets with a final group, routed by all {len(ms)} models.", "",
         "## Findings", ""] + [f"- {o}" for o in observations(res, target, check)] + ["", "## Overall", ""]
    L.append(md_table(["model", "accuracy", "95% CI", "macro recall", "macro F1", "free text", "forms", "top-2", "to Spam",
                       "invalid", "p vs best", "s/ticket"],
                      [[m, pc(a["accuracy"]), ci_s(a["ci"]), pc(a["macro_recall"]), pc(a["macro_f1"]),
                        pc(a["free_text_acc"]["accuracy"]), pc(a["template_acc"]["accuracy"]),
                        pc((a["top2"] or {}).get("accuracy")), a["to_spam"], a["invalid"],
                        "best" if m == res["best"] else fmt(a["vs_best"]["p"], 3), fmt(a["latency_median"], 2)]
                       for m in ms for a in [res["models"][m]["all"]]]))
    L += ["", f"Majority baseline (everything to {res['majority']}): {pc(res['baseline']['all']['accuracy'])}. "
          f"Macro scores over the {len(res['macro_groups'])} groups with enough tickets.", "", "## By group role", ""]
    L.append(md_table(["model"] + [f"{k} (n {res['roles_in_data'][k]})" for k in ROLE_ORDER],
                      [[m] + [pc(res["models"][m]["all"]["roles"][k]["accuracy"]) for k in ROLE_ORDER] for m in ms]))
    L += ["", f"## Confidence and auto-routing ({pc(target, 0)} target on {fit}, applied to {check})", ""]
    L.append(md_table(["model", "AUC right/wrong", "calibration error", "threshold", f"{check} coverage", f"{check} accuracy", "95% CI"],
                      [[m, fmt(a["confidence_auc"], 3), fmt(a["ece"], 3), fmt((a["auto_route"] or {}).get("threshold"), 4),
                        pc(((a["auto_route"] or {}).get("check") or {}).get("coverage")),
                        pc(((a["auto_route"] or {}).get("check") or {}).get("accuracy")),
                        ci_s(((a["auto_route"] or {}).get("check") or {}).get("ci"))]
                       for m in ms for a in [res["models"][m]["all"]]]))
    L += ["", "## Recall per group", ""]
    L.append(md_table(["group", "tickets"] + ms,
                      [[g, n] + [pc(res["models"][m]["all"]["per_group"][g]["recall"], 0) for m in ms] for g, n in res["groups"]]))
    L += ["", "## Most frequent confusions", ""]
    for m in ms:
        L.append(f"- **{m}**: " + "; ".join(f"{e} → {p} ({n})" for (e, p), n in res["models"][m]["all"]["confusions"][:5]))
    path.write_text("\n".join(L) + "\n")


# ---- html ---------------------------------------------------------------------------------------
def esc(s) -> str:
    return html.escape(str(s))


def table(headers: list[str], rows: list[list], first_left: bool = True) -> str:
    th = "".join(f"<th>{esc(h)}</th>" for h in headers)
    trs = "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="tw"><table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>'


def chart_dots(items: list[tuple[str, float | None, tuple | None, str]], title: str, ref: tuple[str, float] | None = None) -> str:
    """Horizontal dot + interval chart, 0-100%. items: (label, value, ci, tooltip)."""
    rowh, left, right, top = 26, 190, 40, 24
    w, h = 720, top + rowh * len(items) + 28
    X = lambda v: left + (w - left - right) * v  # noqa: E731
    g = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(title)}">']
    for t in (0, .25, .5, .75, 1):
        g.append(f'<line class="grid" x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top - 6}" y2="{h - 22}"/>'
                 f'<text class="ax" x="{X(t):.1f}" y="{h - 6}" text-anchor="middle">{int(t * 100)}%</text>')
    if ref:
        g.append(f'<line class="ref" x1="{X(ref[1]):.1f}" x2="{X(ref[1]):.1f}" y1="{top - 10}" y2="{h - 22}"/>'
                 f'<text class="ax" x="{X(ref[1]) + 4:.1f}" y="{top - 12}">{esc(ref[0])}</text>')
    for i, (lab, v, ci, tip) in enumerate(items):
        y = top + rowh * i + rowh / 2
        g.append(f'<text class="lab" x="{left - 10}" y="{y + 4:.1f}" text-anchor="end">{esc(lab)}</text>')
        if v is None:
            continue
        g.append(f'<g class="hit" data-tip="{esc(tip)}"><rect x="{left}" y="{y - rowh / 2:.1f}" width="{w - left - right}" '
                 f'height="{rowh}" fill="transparent"/>')
        if ci:
            g.append(f'<line class="ci" x1="{X(ci[0]):.1f}" x2="{X(ci[1]):.1f}" y1="{y:.1f}" y2="{y:.1f}"/>')
        g.append(f'<circle class="dot" cx="{X(v):.1f}" cy="{y:.1f}" r="5"/>'
                 f'<text class="val" x="{X(ci[1] if ci else v) + 8:.1f}" y="{y + 4:.1f}">{100 * v:.1f}%</text></g>')
    g.append("</svg>")
    return "".join(g)


def chart_bars(items: list[tuple[str, float | None, str, str]], unit_max: float, title: str, axis_fmt) -> str:
    """Horizontal bars from 0. items: (label, value, value text, tooltip)."""
    rowh, left, right, top = 26, 190, 70, 10
    w, h = 720, top + rowh * len(items) + 28
    X = lambda v: left + (w - left - right) * (v / unit_max if unit_max else 0)  # noqa: E731
    g = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(title)}">']
    for t in (0, .25, .5, .75, 1):
        g.append(f'<line class="grid" x1="{X(t * unit_max):.1f}" x2="{X(t * unit_max):.1f}" y1="{top}" y2="{h - 22}"/>'
                 f'<text class="ax" x="{X(t * unit_max):.1f}" y="{h - 6}" text-anchor="middle">{axis_fmt(t * unit_max)}</text>')
    for i, (lab, v, vt, tip) in enumerate(items):
        y = top + rowh * i
        g.append(f'<text class="lab" x="{left - 10}" y="{y + rowh / 2 + 4:.1f}" text-anchor="end">{esc(lab)}</text>')
        if v is None:
            continue
        bw = max(0.0, X(v) - left)
        r = min(4, bw / 2)
        g.append(f'<g class="hit" data-tip="{esc(tip)}"><rect x="{left}" y="{y}" width="{w - left - right}" height="{rowh}" '
                 f'fill="transparent"/><path class="bar" d="M{left},{y + 5} h{bw - r:.1f} q{r:.1f},0 {r:.1f},{r:.1f} '
                 f'v{rowh - 10 - 2 * r:.1f} q0,{r:.1f} -{r:.1f},{r:.1f} h-{bw - r:.1f} z"/>'
                 f'<text class="val" x="{left + bw + 6:.1f}" y="{y + rowh / 2 + 4:.1f}">{esc(vt)}</text></g>')
    g.append("</svg>")
    return "".join(g)


SEQ = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be",
       "#1757ac", "#0f4a96", "#0e3d7e"]


def heatmap(res: dict, ms: list[str]) -> str:
    groups = res["groups"]
    cw, rh, left, top = 78, 24, 300, 96
    w, h = left + cw * len(ms) + 120, top + rh * len(groups) + 6
    g = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="recall per group and model" style="max-width:{w}px">']
    for j, m in enumerate(ms):
        x = left + cw * j + cw / 2
        g.append(f'<text class="lab" transform="translate({x:.1f},{top - 8}) rotate(-35)">{esc(m)}</text>')
    for i, (grp, n) in enumerate(groups):
        y = top + rh * i
        g.append(f'<text class="lab" x="{left - 8}" y="{y + rh / 2 + 4}" text-anchor="end">{esc(grp[:34])} ({n})</text>')
        for j, m in enumerate(ms):
            s = res["models"][m]["all"]["per_group"][grp]
            v = s["recall"]
            col = SEQ[min(len(SEQ) - 1, int(v * (len(SEQ) - 1) + 0.5))] if v is not None else "transparent"
            ink = "#ffffff" if v is not None and v >= 0.55 else "#191919"
            tip = f"{grp} · {m}: {s['tp']} of {s['support']} routed here ({pc(v, 0)})"
            g.append(f'<g class="hit" data-tip="{esc(tip)}"><rect x="{left + cw * j + 1}" y="{y + 1}" width="{cw - 2}" '
                     f'height="{rh - 2}" rx="3" fill="{col}"/><text x="{left + cw * j + cw / 2}" y="{y + rh / 2 + 4}" '
                     f'text-anchor="middle" fill="{ink}" class="cell">{pc(v, 0)}</text></g>')
    g.append("</svg>")
    return "".join(g)


CSS = """
.viz-root{color-scheme:light;--surface-1:#ffffff;--surface-2:#f6f6f6;--text-primary:#191919;--text-secondary:#666666;
--grid:#e4e4e4;--series-1:#257de0;--ref:#9c9c9c;--border:#e0e0e0}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
--surface-1:#191919;--surface-2:#222222;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#333333;--series-1:#338ced;
--ref:#777777;--border:#383838}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--surface-2:#222222;--text-primary:#efefef;
--text-secondary:#9c9c9c;--grid:#333333;--series-1:#338ced;--ref:#777777;--border:#383838}
body{margin:0}.viz-root{background:var(--surface-1);color:var(--text-primary);font:14px/1.5 system-ui,sans-serif;
padding:24px 32px;min-height:100vh}main{max-width:1100px;margin:auto}h1{font-size:22px}h2{font-size:17px;margin-top:36px}
p,.note{color:var(--text-secondary)}svg{width:100%;height:auto;display:block}svg text{font:12px system-ui,sans-serif}
.grid{stroke:var(--grid);stroke-width:1}.ref{stroke:var(--ref);stroke-width:1.5;stroke-dasharray:4 3}
.ax{fill:var(--text-secondary)}.lab{fill:var(--text-primary)}.val{fill:var(--text-secondary)}
.ci{stroke:var(--series-1);stroke-width:2;stroke-linecap:round;opacity:.55}.dot{fill:var(--series-1);stroke:var(--surface-1);stroke-width:2}
.bar{fill:var(--series-1)}.cell{font-size:11px}.hit:hover .dot,.hit:hover .bar{opacity:.8}
.tw{overflow-x:auto}table{border-collapse:collapse;font-size:13px;margin:8px 0}th,td{padding:4px 10px;border-bottom:1px solid var(--border);
text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{color:var(--text-secondary);font-weight:600}
ul li{margin:4px 0}#tip{position:fixed;pointer-events:none;background:var(--surface-2);color:var(--text-primary);
border:1px solid var(--border);border-radius:6px;padding:6px 9px;font-size:12px;display:none;max-width:340px;z-index:9}
"""
JS = """
const tip=document.getElementById('tip');
document.querySelectorAll('.hit').forEach(el=>{el.addEventListener('mousemove',e=>{tip.textContent=el.dataset.tip;
tip.style.display='block';tip.style.left=(e.clientX+14)+'px';tip.style.top=(e.clientY+14)+'px'});
el.addEventListener('mouseleave',()=>{tip.style.display='none'})});
"""


def write_html(res: dict, key: dict, path: Path, source: str, target: float, fit: str, check: str) -> None:
    ms = order(res)
    md_obs = observations(res, target, check)
    obs = "".join(f"<li>{re.sub(r'[*][*](.+?)[*][*]', r'<b>\\1</b>', esc(o))}</li>" for o in md_obs)
    A = {m: res["models"][m]["all"] for m in ms}
    acc = chart_dots([(m, A[m]["accuracy"], A[m]["ci"],
                       f"{m}: {A[m]['correct']} of {A[m]['n']} correct, {pc(A[m]['accuracy'])} (95% CI {ci_s(A[m]['ci'])})")
                      for m in ms], "accuracy per model", (f"majority baseline {pc(res['baseline']['all']['accuracy'], 0)}",
                                                         res["baseline"]["all"]["accuracy"] or 0))
    msort = sorted(ms, key=lambda m: -(A[m]["macro_recall"] or 0))
    macro = chart_bars([(m, A[m]["macro_recall"], pc(A[m]["macro_recall"]), f"{m}: macro recall {pc(A[m]['macro_recall'])}, "
                         f"macro F1 {pc(A[m]['macro_f1'])}") for m in msort], 1.0, "macro recall",
                       lambda v: f"{v * 100:.0f}%")
    cov = [(m, ((A[m]["auto_route"] or {}).get("check") or {})) for m in ms]
    cov.sort(key=lambda mc: -(mc[1].get("coverage") or 0))
    auto = chart_bars([(m, c.get("coverage"), pc(c.get("coverage")),
                        f"{m}: {c.get('routed', 0)} of {c.get('n', 0)} {check} tickets routed automatically, "
                        f"{pc(c.get('accuracy'))} correct (CI {ci_s(c.get('ci'))})") for m, c in cov], 1.0,
                      "auto-route coverage", lambda v: f"{v * 100:.0f}%")
    lsort = sorted(ms, key=lambda m: A[m]["latency_median"] or 0)
    lmax = max((A[m]["latency_p90"] or A[m]["latency_median"] or 0) for m in ms) or 1
    lat = chart_bars([(m, A[m]["latency_median"], f"{fmt(A[m]['latency_median'], 2)} s",
                       f"{m}: median {fmt(A[m]['latency_median'], 2)} s, p90 {fmt(A[m]['latency_p90'], 2)} s per ticket; "
                       f"GPU share {fmt(A[m]['gpu_share'], 2)}") for m in lsort], lmax, "seconds per ticket",
                     lambda v: f"{v:.1f} s")
    overall = table(["model", "accuracy", "95% CI", "macro recall", "macro F1", "free text", "forms", "top-2", "to Spam",
                     "invalid", "McNemar p vs best", "s/ticket", "GPU"],
                    [[m, pc(a["accuracy"]), ci_s(a["ci"]), pc(a["macro_recall"]), pc(a["macro_f1"]),
                      pc(a["free_text_acc"]["accuracy"]), pc(a["template_acc"]["accuracy"]), pc((a["top2"] or {}).get("accuracy")),
                      a["to_spam"], a["invalid"], "best" if m == res["best"] else fmt(a["vs_best"]["p"], 3),
                      fmt(a["latency_median"], 2), fmt(a["gpu_share"], 2)] for m in ms for a in [A[m]]])
    roles = table(["model"] + [f"{k} (n {res['roles_in_data'][k]})" for k in ROLE_ORDER],
                  [[m] + [pc(A[m]["roles"][k]["accuracy"]) for k in ROLE_ORDER] for m in ms])
    splits = table(["model"] + [f"{s} (n {res['models'][ms[0]][s]['n']})" for s in res["splits"]],
                   [[m] + [f"{pc(res['models'][m][s]['accuracy'])} ({ci_s(res['models'][m][s]['ci'])})" for s in res["splits"]]
                    for m in ms])
    conf = table(["model", "AUC right/wrong", "calibration error", "median p_mass", "threshold", f"{fit} coverage",
                  f"{fit} accuracy", f"{check} coverage", f"{check} accuracy", "95% CI"],
                 [[m, fmt(a["confidence_auc"], 3), fmt(a["ece"], 3), fmt(a["p_mass_median"], 3), fmt(ar.get("threshold"), 4),
                   pc((ar.get("fit") or {}).get("coverage")), pc((ar.get("fit") or {}).get("accuracy")),
                   pc((ar.get("check") or {}).get("coverage")), pc((ar.get("check") or {}).get("accuracy")),
                   ci_s((ar.get("check") or {}).get("ci"))] for m in ms for a in [A[m]] for ar in [a["auto_route"] or {}]])
    pg = table(["group", "tickets"] + [f"{m} R / P" for m in ms],
               [[g, n] + [f"{pc(A[m]['per_group'][g]['recall'], 0)} / {pc(A[m]['per_group'][g]['precision'], 0)}" for m in ms]
                for g, n in res["groups"]])
    cf = "".join(f"<li><b>{esc(m)}</b>: " + esc("; ".join(f"{e} → {p} ({n})" for (e, p), n in A[m]["confusions"][:6])) + "</li>"
                 for m in ms)
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ticket routing by local models</title><style>{CSS}</style></head><body><div class="viz-root"><main>
<h1>Ticket routing by local models</h1>
<p>{res['n_tickets']} legitimate, closed tickets with a final group, routed by {len(ms)} local models (paired: every model
saw the same tickets). Prompt {esc(key['prompt_version'])}, groups file {esc(key['groups_sha'])}, {esc(key['variant'])}.
Source: {esc(source)}. Invalid answers count as wrong.</p>
<h2>Findings</h2><ul>{obs}</ul>
<h2>Accuracy with 95% interval</h2><p class="note">Share of tickets routed to their labelled group. The dashed line is the
majority baseline (every ticket to {esc(res['majority'])}).</p>{acc}
<h2>Macro recall</h2><p class="note">Mean recall over the {len(res['macro_groups'])} groups with enough tickets: every group
weighs the same, so the large form-driven group can't dominate.</p>{macro}
<h2>Recall per group</h2><p class="note">Share of each group's tickets the model routed there (darker = higher).
Hover for counts.</p>{heatmap(res, ms)}
<h2>Auto-routing on {esc(check)}</h2><p class="note">Share of {esc(check)} tickets a model could route without a person, using
the confidence threshold that reaches {pc(target, 0)} accuracy on {esc(fit)}.</p>{auto}
<h2>Speed</h2>{lat}
<h2>Tables</h2><h3>Overall</h3>{overall}<h3>By split</h3>{splits}
<h3>By group role</h3><p class="note">frontline = Routing, fallback = Operations, parking = Security and CERT,
unowned = Simulation, Other inquiries, Share data, models and software; topic = all others.</p>{roles}
<h3>Confidence and auto-routing</h3>{conf}<h3>Recall / precision per group</h3>{pg}
<h3>Most frequent confusions (labelled → answered)</h3><ul>{cf}</ul>
<p class="note">All models agree on {res['agreement_all']} of {res['n_tickets']} tickets; no model routes {res['nobody_right']}
correctly.</p></main><div id="tip"></div></div><script>{JS}</script></body></html>"""
    path.write_text(page)


# ---- main ---------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preds", type=Path, help="predictions file from group_models.py")
    ap.add_argument("--models", help="comma-separated models to compare (default: all in the file)")
    ap.add_argument("--groups-sha", help="compare rows of this groups file (default: the latest row's)")
    ap.add_argument("--variant", choices=["all-groups", "described-only"], help="default: the latest row's")
    ap.add_argument("--roles", type=Path, help='group roles, "Group name: role" per line')
    ap.add_argument("--min-group", type=int, default=5, help="groups with fewer tickets stay out of macro scores (default %(default)s)")
    ap.add_argument("--template-min", type=int, default=10,
                    help="a subject seen this often is a form template (default %(default)s)")
    ap.add_argument("--target", type=float, default=0.95, help="auto-route accuracy target (default %(default)s)")
    ap.add_argument("--fit", default="train", help="split to set the auto-route threshold on (default %(default)s)")
    ap.add_argument("--check", default="test", help="split to check it on (default %(default)s)")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--csv-dir", type=Path)
    ap.add_argument("--md", type=Path, help="readable summary in Markdown")
    ap.add_argument("--html", type=Path)
    args = ap.parse_args()

    models, key = load(args.preds, args.groups_sha, args.variant)
    if args.models:
        want = [m.strip() for m in args.models.split(",") if m.strip()]
        missing = [m for m in want if m not in models]
        if missing:
            sys.exit(f"no predictions for {', '.join(missing)}; in the file: {', '.join(models)}")
        models = {m: models[m] for m in want}
    res = evaluate(models, read_roles(args.roles), args.min_group, args.template_min, args.target, args.fit, args.check)
    print_report(res, key, args.target, args.fit, args.check)
    if args.json:
        args.json.write_text(json.dumps(jsonable({"key": key, **res}), indent=2, ensure_ascii=False) + "\n")
        print(f"\nresults: {args.json}")
    if args.csv_dir:
        write_csv(res, args.csv_dir)
        print(f"tables: {args.csv_dir}/")
    if args.md:
        write_md(res, key, args.md, args.preds.name, args.target, args.fit, args.check)
        print(f"summary: {args.md}")
    if args.html:
        write_html(res, key, args.html, args.preds.name, args.target, args.fit, args.check)
        print(f"page: {args.html}")


if __name__ == "__main__":
    main()
