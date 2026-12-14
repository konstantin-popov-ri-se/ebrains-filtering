# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""RQ2: how accurately can tickets be routed on the first try? Systems vs baselines, by group role.

    uv run eval/routing_report.py RELEASE preds-qwen.jsonl preds-builtin.jsonl
    uv run eval/routing_report.py RELEASE preds/*.jsonl --roles ROLES --confusion-dir confusion/

Prediction files: --predictions from eval/model_compare.py or env/suggest_routing.py, and from
env/export_builtin_predictions.py for Zammad's own AI agent (refs and labels, no text). Each file and
model is one system; all systems are scored on the legitimate tickets that every system answered,
so the numbers are paired.

Baselines, computed here from the release (train split → the same test tickets):
  majority        every ticket to the most frequent destination in train
  naive Bayes     a word-count classifier on subject + first customer message, trained on train
                  (a "no LLM" baseline; stdlib only)

Group roles (frontline support manual; README-data-issues.md, "Label quality"): a label in a fallback,
parking or unowned group says where a ticket ended up, not necessarily where it belongs, and
"Routing" says the frontline handled it. So accuracy is reported per role:
  topic       a team that owns a subject (default for any group not listed)
  frontline   Routing
  fallback    Operations
  parking     Security and CERT
  unowned     Simulation, Other Inquiries, Share data, models and software
--roles FILE overrides these, one "Group name: role" per line. Groups in the data that the roles
don't name are listed, so the mapping can be checked.

Only test-split tickets are scored (the baselines are trained on the training split).

Per system: accuracy with 95% Wilson interval; per role; macro recall over groups with at least
--min-group tickets; top-2 accuracy when the predictions carry a runner-up; legitimate tickets
sent to Spam; an exact McNemar test against each baseline on the same tickets. --confusion-dir
writes one confusion matrix (expected × predicted counts) per system as CSV. Prints aggregates and
group names only.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_compare import first_customer_text  # noqa: E402
from suggestion_signals import load_voters, suggestion, wilson  # noqa: E402

DEFAULT_ROLES = {"Routing": "frontline", "Operations": "fallback", "Security and CERT": "parking",
                 "Simulation": "unowned", "Other Inquiries": "unowned", "Share data, models and software": "unowned"}
ROLE_ORDER = ["topic", "frontline", "fallback", "parking", "unowned"]
TOKEN = re.compile(r"[a-zà-ÿ0-9]{2,}")


def read_roles(path: Path | None) -> dict[str, str]:
    if not path:
        return dict(DEFAULT_ROLES)
    roles = {}
    for line in path.read_text().splitlines():
        if line.strip() and not line.lstrip().startswith("#") and ":" in line:
            g, role = line.rsplit(":", 1)
            if role.strip() not in ROLE_ORDER:
                sys.exit(f"unknown role {role.strip()!r} for {g.strip()!r}; use one of {', '.join(ROLE_ORDER)}")
            roles[g.strip()] = role.strip()
    return roles


class NaiveBayes:
    def __init__(self, docs: list[tuple[str, str]]) -> None:
        self.prior = collections.Counter(y for _, y in docs)
        self.words: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        for text, y in docs:
            self.words[y].update(TOKEN.findall(text.lower()))
        self.vocab = {w for c in self.words.values() for w in c}
        self.total = {y: sum(c.values()) for y, c in self.words.items()}
        self.n = sum(self.prior.values())

    def ranked(self, text: str) -> list[str]:
        toks = TOKEN.findall(text.lower())
        v = len(self.vocab) + 1
        score = {y: math.log(self.prior[y] / self.n)
                 + sum(math.log((self.words[y][w] + 1) / (self.total[y] + v)) for w in toks)
                 for y in self.prior}
        return sorted(score, key=score.get, reverse=True)


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value: b, c = tickets only system A / only system B got right."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("release", type=Path, help="release folder or tickets.jsonl (labels and baseline training)")
    ap.add_argument("predictions", type=Path, nargs="*", help="prediction files")
    ap.add_argument("--roles", type=Path, help='group roles, "Group name: role" per line')
    ap.add_argument("--min-group", type=int, default=3, help="groups with fewer test tickets are left out of macro recall")
    ap.add_argument("--refs-from", choices=["intersection", "union"], default="intersection",
                    help="score on tickets every system answered (default), or on all (missing = wrong)")
    ap.add_argument("--confusion-dir", type=Path)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    path = args.release / "tickets.jsonl" if args.release.is_dir() else args.release
    records = {r["ref"]: r for r in map(json.loads, path.open())}
    roles = read_roles(args.roles)

    # systems: prediction files, then baselines on the same tickets
    voters = load_voters(args.predictions) if args.predictions else {}
    preds: dict[str, dict[str, tuple[str, str | None]]] = {
        name: {ref: (suggestion(row), row.get("runner_up")) for ref, row in rows.items()}
        for name, rows in voters.items()}
    expected: dict[str, str] = {}
    for rows in voters.values():
        for ref, row in rows.items():
            if not row.get("expected_spam") and row.get("expected_destination"):
                expected[ref] = row["expected_destination"]
    if not voters:  # baselines only: the release's legitimate test items
        expected = {ref: r["labels"]["destination"] for ref, r in records.items()
                    if r.get("split") == "test" and r.get("labels") and not r["labels"]["spam"]
                    and r["labels"].get("label_final") and r["labels"].get("destination")
                    and first_customer_text(r, 10)}
    refs = set(expected)
    if args.refs_from == "intersection":
        for p in preds.values():
            refs &= set(p)
    left_out = sum(1 for r in refs if r in records and records[r].get("split") != "test")
    refs = sorted(r for r in refs if r in records and records[r].get("split") == "test")
    if left_out:
        print(f"left out {left_out} training-split tickets (the naive Bayes baseline is trained on them)")
    if not refs:
        sys.exit("no legitimate tickets common to all systems")

    train = [r for r in records.values() if r.get("split") == "train" and r.get("labels")
             and not r["labels"]["spam"] and r["labels"].get("label_final") and r["labels"].get("destination")]
    majority = collections.Counter(r["labels"]["destination"] for r in train).most_common(1)[0][0]
    nb = NaiveBayes([(f"{r['input'].get('subject') or ''} {first_customer_text(r, 6000)}", r["labels"]["destination"])
                     for r in train if first_customer_text(r, 10)])
    text = {ref: f"{records[ref]['input'].get('subject') or ''} {first_customer_text(records[ref], 6000)}" for ref in refs}
    baselines = {"baseline: majority": {ref: (majority, None) for ref in refs},
                 "baseline: naive Bayes": {ref: tuple(nb.ranked(text[ref])[:2]) for ref in refs}}
    systems = {**preds, **baselines}

    groups_in_data = sorted(set(expected[r] for r in refs))
    unnamed = [g for g in groups_in_data if g not in roles]
    role_of = lambda g: roles.get(g, "topic")  # noqa: E731
    print(f"{len(refs)} legitimate tickets scored ({args.refs_from} of {len(preds)} prediction systems); "
          f"{len(train)} legitimate training tickets for the baselines (majority: {majority})")
    print("expected groups by role: " + "; ".join(
        f"{role} {sum(role_of(expected[r]) == role for r in refs)}" for role in ROLE_ORDER))
    print("groups counted as topic (not named in the roles): " + (", ".join(unnamed) or "-"))

    out: dict = {"tickets": len(refs), "roles": {g: role_of(g) for g in groups_in_data}, "systems": {}}
    print(f"\n{'system':<52} {'acc':>5} {'95% CI':>11} {'top-2':>6} " + " ".join(f"{r:>9}" for r in ROLE_ORDER)
          + f" {'macroR':>7} {'→Spam':>6}")
    for name, p in systems.items():
        right = {ref: p.get(ref, ("?", None))[0] == expected[ref] for ref in refs}
        k = sum(right.values())
        lo, hi = wilson(k, len(refs))
        has_top2 = any(v[1] for v in p.values())
        top2 = sum(right[r] or p.get(r, ("?", None))[1] == expected[r] for r in refs) if has_top2 else None
        per_role = {}
        for role in ROLE_ORDER:
            rs = [r for r in refs if role_of(expected[r]) == role]
            per_role[role] = (sum(right[r] for r in rs), len(rs))
        per_group = collections.defaultdict(lambda: [0, 0])
        for r in refs:
            per_group[expected[r]][0] += right[r]
            per_group[expected[r]][1] += 1
        big = [v for v in per_group.values() if v[1] >= args.min_group]
        macro = sum(a / n for a, n in big) / len(big) if big else None
        to_spam = sum(p.get(r, ("?", None))[0] == "Spam" for r in refs)
        cell = lambda a, n: f"{a}/{n}" if n else "-"  # noqa: E731
        print(f"{name[:52]:<52} {k / len(refs):>5.2f} {lo:>5.2f}-{hi:<5.2f} "
              f"{(f'{top2 / len(refs):.2f}' if top2 is not None else '-'):>6} "
              + " ".join(f"{cell(*per_role[role]):>9}" for role in ROLE_ORDER)
              + f" {(f'{macro:.2f}' if macro is not None else '-'):>7} {to_spam:>6}")
        out["systems"][name] = {"accuracy": round(k / len(refs), 3), "ci95": [round(lo, 3), round(hi, 3)],
                                "top2": round(top2 / len(refs), 3) if top2 is not None else None,
                                "per_role": {r: {"right": a, "n": n} for r, (a, n) in per_role.items()},
                                "per_group": {g: {"right": a, "n": n} for g, (a, n) in per_group.items()},
                                "macro_recall": round(macro, 3) if macro is not None else None,
                                "legit_to_spam": to_spam, "_right": right}
        if args.confusion_dir:
            args.confusion_dir.mkdir(parents=True, exist_ok=True)
            m = collections.Counter((expected[r], p.get(r, ("?", None))[0]) for r in refs)
            cols = sorted({c for _, c in m})
            fname = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") + ".csv"
            with (args.confusion_dir / fname).open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["expected \\ predicted", *cols])
                for g in groups_in_data:
                    w.writerow([g, *[m[(g, c)] for c in cols]])

    print("\nper role, a = right / n. The fallback, parking, unowned and frontline labels say who handled a "
          "ticket,\nnot always what it is about: read 'topic' as the routing accuracy that matters most.")

    print("\npaired comparison with the baselines (exact McNemar; b = only the system right, c = only the baseline right)")
    for name in preds:
        for base in baselines:
            a, bl = out["systems"][name]["_right"], out["systems"][base]["_right"]
            b = sum(a[r] and not bl[r] for r in refs)
            c = sum(bl[r] and not a[r] for r in refs)
            pv = mcnemar_p(b, c)
            print(f"   {name[:48]:<48} vs {base[10:]:<12} b {b:>3}  c {c:>3}  p {pv:.3g}")
            out["systems"][name].setdefault("vs_baselines", {})[base] = {"b": b, "c": c, "p": round(pv, 4)}

    print("\nper expected group (right / n), systems in the order above:")
    names = list(systems)
    for g in sorted(groups_in_data, key=lambda g: -sum(expected[r] == g for r in refs)):
        print(f"   {g[:40]:<40} {role_of(g):<9} "
              + " ".join(f"{out['systems'][n]['per_group'][g]['right']:>3}/{out['systems'][n]['per_group'][g]['n']:<3}"
                         for n in names))

    for s in out["systems"].values():
        s.pop("_right")
    if args.json:
        args.json.write_text(json.dumps(out, indent=2) + "\n")
        print(f"\nresults: {args.json}")


if __name__ == "__main__":
    main()
