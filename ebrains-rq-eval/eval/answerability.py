# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""RQ3: how many questions are simple enough to answer, and are the drafts grounded?

The data has no answerability labels (README-data-issues.md), so this is a human-labelling
workflow. Everything runs locally on an approved machine; the sheets hold ticket text (tier 1)
and are written with mode 600. Never paste them into a cloud service. Screens show counts only.

1. Sample legitimate, closed tickets and write a labelling sheet:

    uv run eval/answerability.py sample RELEASE -o answerability --n 100 --overlap 25

   answerability/sheet.md          subject, first customer message, and (below a rule) what the agent
                                   replied, per ticket
   answerability/labels-A.csv      rater A: all tickets
   answerability/labels-B.csv      rater B: --overlap tickets also in A, for agreement

   The sample is simple random, not capped per template, so its answerable share estimates the
   real traffic's. Per-group numbers are reported too, but small groups get few tickets.

2. Summarise the filled-in labels:

    uv run eval/answerability.py summarize answerability/labels-A.csv answerability/labels-B.csv

   answerable share (yes, and yes + partly) with 95% Wilson intervals, per final group and per reason,
   Cohen's kappa between the raters on the overlap, and a monthly projection.

3. Draft answers for the tickets labelled yes or partly, grounded in a knowledge source, with a
   local model:

    uv run eval/answerability.py drafts RELEASE answerability/labels-A.csv -o answerability \\
        --model qwen3-coder:30b [--kb KNOWLEDGE_DIR] [--no-past-tickets]

   Sources: the release's Q&A candidates from the training split (views/qa_pairs.jsonl; never the
   ticket itself) and, with --kb, approved knowledge as .md/.txt files. The --top-k best matches
   (BM25 on the question) go into the prompt as [S1]..[Sk]; the model must cite them or answer
   CANNOT_ANSWER.
   answerability/drafts.md          question, sources, draft, reference reply, per ticket
   answerability/grounding.csv      to fill in per draft (see the columns below)

4. Summarise the grounding ratings:

    uv run eval/answerability.py grounded answerability/grounding.csv

Label columns (labels-*.csv):
  answerable   yes      first line could send a complete, correct answer from documentation or
                        approved knowledge, without account actions, team investigation or exceptions
               partly   a standard reply covers part of it, or the right answer is a standard next
                        step (e.g. "please use the registration form")
               no       needs a team, an account or system action, an exception, or information
                        only the customer has
               -        can't judge (left out)
  reason       for partly/no: account-action, needs-team, needs-customer-info, exception-or-policy,
               not-a-request, other
  topic        a few words: what knowledge an answer needs (free text)

Grounding columns (grounding.csv), counted by the rater from drafts.md:
  claims        factual statements in the draft
  supported     claims the cited sources support
  unsupported   claims the sources don't support (made up, or from the model's own knowledge)
  contradicted  claims the sources contradict
  citations_ok  yes/no: the [S..] citations point at the sources that support the claims
  usable        as-is / edit / no: would an agent send it
  abstained     yes when the model answered CANNOT_ANSWER (then claims are 0)
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import random
import re
import sys
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_compare import first_customer_text, ollama  # noqa: E402
from suggestion_signals import wilson  # noqa: E402

ANSWERABLE = ["yes", "partly", "no"]
REASONS = ["account-action", "needs-team", "needs-customer-info", "exception-or-policy", "not-a-request", "other"]
LABEL_FIELDS = ["ref", "final_group", "answerable", "reason", "topic", "notes"]
GROUND_FIELDS = ["ref", "answerable", "sources_used", "claims", "supported", "unsupported", "contradicted",
                 "citations_ok", "usable", "abstained", "notes"]
TOKEN = re.compile(r"[a-zà-ÿ0-9]{2,}")
DRAFT_PROMPT_VERSION = "draft-v1 (cite sources or CANNOT_ANSWER)"
DRAFT_SYSTEM = (
    "You draft replies for the EBRAINS research infrastructure helpdesk. Use ONLY the numbered sources "
    "given. Every factual statement must be followed by its source, e.g. [S2]. If the sources don't "
    "contain what is needed to answer, reply exactly CANNOT_ANSWER and nothing else. Be brief and "
    "polite; don't invent links, names, procedures or deadlines. Don't sign the reply."
)


def private_write(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(0o600)


def read_csv(path: Path) -> list[dict]:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    return list(csv.DictReader(text.splitlines()))


def agent_replies(rec: dict) -> list[str]:
    return [m.get("body_text") or "" for m in rec["input"]["messages"] if m.get("author_role") == "agent"]


def eligible(rec: dict, split: str) -> bool:
    lab = rec.get("labels")
    return bool(lab) and not lab.get("spam") and lab.get("final_state") == "closed" \
        and (split == "all" or rec.get("split") == split) and bool(first_customer_text(rec, 10))


# 1. sample ------------------------------------------------------------------------------------
def cmd_sample(args: argparse.Namespace) -> None:
    path = args.release / "tickets.jsonl" if args.release.is_dir() else args.release
    pool = sorted((r for r in map(json.loads, path.open()) if eligible(r, args.split)), key=lambda r: r["ref"])
    if len(pool) < args.n:
        sys.exit(f"only {len(pool)} eligible tickets, fewer than --n {args.n}")
    rng = random.Random(args.seed)
    chosen = rng.sample(pool, args.n)
    overlap = {r["ref"] for r in rng.sample(chosen, min(args.overlap, args.n))}
    args.outdir.mkdir(parents=True, exist_ok=True)

    md = [f"# Answerability labelling ({args.n} tickets, split {args.split}, seed {args.seed})", "",
          "Pseudonymised data (tier 1): read locally only. Judge from the customer's message; the agent's "
          "reply below the rule shows what happened, but answer the question: could the first line have "
          "answered this from documentation or approved knowledge alone?", "",
          "answerable: yes / partly / no / - ; reason (partly, no): " + ", ".join(REASONS), ""]
    for i, r in enumerate(chosen, 1):
        md += [f"## {i}. {r['ref']}" + (" (also rater B)" if r["ref"] in overlap else ""), "",
               f"**Subject:** {r['input'].get('subject') or ''}", "", "```",
               first_customer_text(r, 8000), "```", "", "---", "",
               f"*Final group: {r['labels'].get('destination')}. Agent replies: {len(agent_replies(r))}.*", ""]
        for j, a in enumerate(agent_replies(r)[:2], 1):
            md += [f"*Agent reply {j}:*", "", "```", a[:3000], "```", ""]
    private_write(args.outdir / "sheet.md", "\n".join(md) + "\n")
    for rater, refs in (("A", [r["ref"] for r in chosen]), ("B", sorted(overlap, key=lambda _: rng.random()))):
        rows = [{"ref": ref, "final_group": next(r["labels"].get("destination") for r in chosen if r["ref"] == ref)}
                for ref in refs]
        with (args.outdir / f"labels-{rater}.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=LABEL_FIELDS)
            w.writeheader()
            w.writerows(rows)
        (args.outdir / f"labels-{rater}.csv").chmod(0o600)
    meta = {"split": args.split, "n": args.n, "overlap": len(overlap), "seed": args.seed, "pool": len(pool),
            "pool_months": len({r["input"]["created_at"][:7] for r in pool if r["input"].get("created_at")})}
    (args.outdir / "sample.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"sampled {args.n} of {len(pool)} eligible tickets ({len(overlap)} also for rater B); "
          f"wrote {args.outdir}/sheet.md, labels-A.csv, labels-B.csv")


# 2. summarize ----------------------------------------------------------------------------------
def kappa(pairs: list[tuple[str, str]]) -> float | None:
    if not pairs:
        return None
    cats = sorted({a for a, _ in pairs} | {b for _, b in pairs})
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    pa, pb = collections.Counter(a for a, _ in pairs), collections.Counter(b for _, b in pairs)
    pe = sum(pa[c] * pb[c] for c in cats) / n / n
    return round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0


def cmd_summarize(args: argparse.Namespace) -> None:
    a_rows = read_csv(args.labels_a)
    bad = [r["ref"] for r in a_rows if r["answerable"].strip().lower() not in ANSWERABLE + ["-", ""]]
    if bad:
        sys.exit(f"{len(bad)} rows have an answerable value other than {ANSWERABLE} or '-', e.g. {bad[0]}")
    blank = [r["ref"] for r in a_rows if not r["answerable"].strip()]
    if blank:
        sys.exit(f"{len(blank)} rows are not labelled yet (use '-' for can't judge), e.g. {blank[0]}")
    judged = [r for r in a_rows if r["answerable"].strip().lower() in ANSWERABLE]
    n = len(judged)
    val = lambda r: r["answerable"].strip().lower()  # noqa: E731
    yes = sum(val(r) == "yes" for r in judged)
    part = sum(val(r) == "partly" for r in judged)
    out: dict = {"judged": n, "not_judged": len(a_rows) - n}
    print(f"rater A: {n} tickets judged ({len(a_rows) - n} can't judge)")
    for label, k in (("yes", yes), ("yes or partly", yes + part)):
        lo, hi = wilson(k, n)
        print(f"   answerable {label:<14} {k:>4}/{n:<4} {k / n:.2f}  (95% {lo:.2f}-{hi:.2f})")
        out[f"share_{label.replace(' ', '_')}"] = {"k": k, "n": n, "share": round(k / n, 3), "ci95": [round(lo, 3), round(hi, 3)]}

    reasons = collections.Counter(r["reason"].strip().lower() or "(none)" for r in judged if val(r) != "yes")
    print("   reasons (partly, no): " + ", ".join(f"{k} {v}" for k, v in reasons.most_common()))
    out["reasons"] = dict(reasons)
    per_group = collections.defaultdict(collections.Counter)
    for r in judged:
        per_group[r["final_group"]][val(r)] += 1
    print(f"   {'final group':<40} {'yes':>4} {'partly':>7} {'no':>4}")
    for g, c in sorted(per_group.items(), key=lambda kv: -sum(kv[1].values())):
        print(f"   {g[:40]:<40} {c['yes']:>4} {c['partly']:>7} {c['no']:>4}")
    out["per_group"] = {g: dict(c) for g, c in per_group.items()}

    if args.labels_b:
        b = {r["ref"]: r["answerable"].strip().lower() for r in read_csv(args.labels_b)}
        a = {r["ref"]: val(r) for r in a_rows}
        pairs = [(a[ref], b[ref]) for ref in b if a.get(ref) in ANSWERABLE and b[ref] in ANSWERABLE]
        binary = [(x == "yes", y == "yes") for x, y in pairs]
        k3, k2 = kappa(pairs), kappa([(str(x), str(y)) for x, y in binary])
        agree = sum(x == y for x, y in pairs)
        print(f"\nagreement A vs B on {len(pairs)} tickets: {agree} identical; Cohen's kappa {k3} (yes/partly/no), "
              f"{k2} (yes vs not)")
        print("   confusion (A rows, B columns): " + "; ".join(
            f"{x}: " + " ".join(f"{sum(1 for p in pairs if p == (x, y))}" for y in ANSWERABLE) for x in ANSWERABLE))
        out["agreement"] = {"n": len(pairs), "identical": agree, "kappa_3class": k3, "kappa_yes_vs_not": k2}
        if k3 is not None and k3 < 0.6:
            print("   kappa below 0.6: sharpen the definitions and relabel the disagreements before trusting the share")

    meta_path = args.labels_a.with_name("sample.json")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        per_month = meta["pool"] / max(1, meta["pool_months"])
        print(f"\nprojection: ~{per_month:.0f} closed legitimate tickets with text per month in the sampled pool → "
              f"~{yes / n * per_month:.0f} answerable (yes), ~{(yes + part) / n * per_month:.0f} with partly. "
              "The pool only holds tickets seen in the data (mostly Routing first messages).")
        out["projection_per_month"] = {"pool": round(per_month, 1), "yes": round(yes / n * per_month, 1),
                                       "yes_or_partly": round((yes + part) / n * per_month, 1)}
    res = args.labels_a.with_name("answerability-result.json")
    res.write_text(json.dumps(out, indent=2) + "\n")
    print(f"results: {res}")


# 3. drafts ---------------------------------------------------------------------------------------
class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.toks = [TOKEN.findall(d.lower()) for d in docs]
        self.k1, self.b = k1, b
        self.avg = sum(map(len, self.toks)) / max(1, len(self.toks))
        df = collections.Counter(w for t in self.toks for w in set(t))
        n = len(self.toks)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.tf = [collections.Counter(t) for t in self.toks]

    def top(self, query: str, k: int, exclude: set[int] = frozenset()) -> list[tuple[int, float]]:
        q = set(TOKEN.findall(query.lower()))
        scores = []
        for i, tf in enumerate(self.tf):
            if i in exclude:
                continue
            dl = len(self.toks[i]) or 1
            s = sum(self.idf[w] * tf[w] * (self.k1 + 1) / (tf[w] + self.k1 * (1 - self.b + self.b * dl / self.avg))
                    for w in q if w in tf)
            if s > 0:
                scores.append((i, s))
        return sorted(scores, key=lambda x: -x[1])[:k]


def cmd_drafts(args: argparse.Namespace) -> None:
    if urllib.parse.urlparse(args.url).hostname not in ("127.0.0.1", "localhost", "::1", "host.docker.internal"):
        sys.exit(f"refusing {args.url}: ticket text goes only to a local model server")
    rel = args.release if args.release.is_dir() else args.release.parent
    records = {r["ref"]: r for r in map(json.loads, (rel / "tickets.jsonl").open())}
    labels = [r for r in read_csv(args.labels) if r["answerable"].strip().lower() in args.include]
    sources: list[dict] = []
    if not args.no_past_tickets and (rel / "views" / "qa_pairs.jsonl").exists():
        for q in map(json.loads, (rel / "views" / "qa_pairs.jsonl").open()):
            if q.get("split") == "train":
                sources.append({"kind": "past ticket", "ref": q["source_ticket"],
                                "text": f"Question: {q['question'][:1500]}\nAnswer: {q['answer'][:1500]}"})
    if args.kb:
        for f in sorted(args.kb.rglob("*")):
            if f.suffix in (".md", ".txt") and f.is_file():
                text = f.read_text(errors="replace")
                for k, chunk in enumerate(re.split(r"\n(?=#)|\n{2,}(?=\S)", text)):  # by heading or paragraph
                    if len(chunk.strip()) > 80:
                        sources.append({"kind": "knowledge", "ref": f"{f.name}#{k}", "text": chunk.strip()[:2000]})
    if not sources:
        sys.exit("no sources: the release has no views/qa_pairs.jsonl and no --kb was given")
    index = BM25([s["text"] for s in sources])
    print(f"{len(labels)} tickets labelled {'/'.join(args.include)}; {len(sources)} source passages "
          f"({sum(s['kind'] == 'knowledge' for s in sources)} approved knowledge)")

    md = [f"# Draft answers ({DRAFT_PROMPT_VERSION}, model {args.model}, top-{args.top_k} sources)", "",
          "Pseudonymised data (tier 1): read locally only. Rate each draft in grounding.csv.", ""]
    rows, c = [], collections.Counter()
    for lab in labels:
        r = records.get(lab["ref"])
        if not r:
            c["not in release"] += 1
            continue
        question = f"{r['input'].get('subject') or ''}\n{first_customer_text(r, 4000)}"
        same = {i for i, s in enumerate(sources) if s["ref"] == r["ref"]}  # never the ticket's own answer
        hits = index.top(question, args.top_k, exclude=same)
        block = "\n\n".join(f"[S{j}] ({sources[i]['kind']})\n{sources[i]['text']}" for j, (i, _) in enumerate(hits, 1))
        try:
            resp = ollama(args.url, "chat", {
                "model": args.model, "stream": False, "think": False,
                "messages": [{"role": "system", "content": DRAFT_SYSTEM},
                             {"role": "user", "content": f"Sources:\n{block or '(none)'}\n\nTicket:\n{question}"}],
                "options": {"temperature": 0, "seed": 1, "num_ctx": args.num_ctx}})
            draft = resp["message"]["content"].strip()
        except Exception as e:  # keep going; the row is marked
            draft, c["failed"] = f"(failed: {type(e).__name__})", c["failed"] + 1
        abstained = draft.startswith("CANNOT_ANSWER")
        c["abstained" if abstained else "drafted"] += 1
        reply = (agent_replies(r) or ["(none)"])[-1]
        md += [f"## {lab['ref']} ({lab['answerable']})", "", "**Ticket:**", "", "```", question, "```", "",
               "**Sources:**", ""]
        md += [f"- [S{j}] {sources[i]['kind']} {sources[i]['ref']} (score {s:.1f})" for j, (i, s) in enumerate(hits, 1)]
        md += ["", "<details><summary>source text</summary>", "", "```", block, "```", "", "</details>", "",
               "**Draft:**", "", draft, "", "**What the agent replied:**", "", "```", reply[:3000], "```", ""]
        rows.append({"ref": lab["ref"], "answerable": lab["answerable"], "sources_used": len(hits),
                     "abstained": "yes" if abstained else ""})
    args.outdir.mkdir(parents=True, exist_ok=True)
    private_write(args.outdir / "drafts.md", "\n".join(md) + "\n")
    with (args.outdir / "grounding.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=GROUND_FIELDS)
        w.writeheader()
        w.writerows(rows)
    (args.outdir / "grounding.csv").chmod(0o600)
    try:
        ollama(args.url, "generate", {"model": args.model, "keep_alive": 0})
    except Exception:
        pass
    print("done: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items()))
          + f"; wrote {args.outdir}/drafts.md and grounding.csv")


# 4. grounded -------------------------------------------------------------------------------------
def cmd_grounded(args: argparse.Namespace) -> None:
    rows = read_csv(args.grounding)
    num = lambda v: int(v) if str(v).strip().isdigit() else None  # noqa: E731
    rated = [r for r in rows if r.get("abstained", "").strip().lower() == "yes" or num(r.get("claims")) is not None]
    if len(rated) < len(rows):
        print(f"NOTE: {len(rows) - len(rated)} drafts not rated yet (no claim count), left out")
    abst = [r for r in rated if r.get("abstained", "").strip().lower() == "yes"]
    answered = [r for r in rated if r not in abst]
    tot = {k: sum(num(r.get(k)) or 0 for r in answered) for k in ("claims", "supported", "unsupported", "contradicted")}
    fully = sum((num(r.get("claims")) or 0) > 0 and (num(r.get("supported")) or 0) == num(r.get("claims"))
                for r in answered)
    usable = collections.Counter(r.get("usable", "").strip().lower() or "(blank)" for r in answered)
    cites = collections.Counter(r.get("citations_ok", "").strip().lower() or "(blank)" for r in answered)
    n = len(answered)
    out = {"rated": len(rated), "abstained": len(abst), "answered": n, **tot, "fully_grounded": fully,
           "usable": dict(usable), "citations_ok": dict(cites)}
    print(f"{len(rated)} drafts rated: {len(abst)} abstained (CANNOT_ANSWER), {n} answered")
    if tot["claims"]:
        print(f"   claims {tot['claims']}: supported {tot['supported']} ({tot['supported'] / tot['claims']:.2f}), "
              f"unsupported {tot['unsupported']}, contradicted {tot['contradicted']}")
    if n:
        lo, hi = wilson(fully, n)
        print(f"   drafts with every claim supported: {fully}/{n} {fully / n:.2f} (95% {lo:.2f}-{hi:.2f})")
        ok = usable.get("as-is", 0) + usable.get("edit", 0)
        lo, hi = wilson(ok, n)
        print(f"   usable as-is {usable.get('as-is', 0)}, after editing {usable.get('edit', 0)}, not {usable.get('no', 0)} "
              f"→ usable {ok}/{n} {ok / n:.2f} (95% {lo:.2f}-{hi:.2f})")
        print("   citations right: " + ", ".join(f"{k} {v}" for k, v in cites.most_common()))
        by_lab = collections.defaultdict(lambda: [0, 0])
        for r in answered:
            by_lab[r.get("answerable", "?")][0] += r.get("usable", "").strip().lower() in ("as-is", "edit")
            by_lab[r.get("answerable", "?")][1] += 1
        print("   usable by answerability label: " + ", ".join(f"{k} {a}/{b}" for k, (a, b) in by_lab.items()))
        out["usable_by_label"] = {k: {"usable": a, "n": b} for k, (a, b) in by_lab.items()}
    res = args.grounding.with_name("grounding-result.json")
    res.write_text(json.dumps(out, indent=2) + "\n")
    print(f"results: {res}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample", help="draw the labelling sample")
    s.add_argument("release", type=Path)
    s.add_argument("-o", "--outdir", type=Path, required=True)
    s.add_argument("--n", type=int, default=100)
    s.add_argument("--overlap", type=int, default=25, help="tickets also labelled by rater B")
    s.add_argument("--split", choices=["train", "test", "all"], default="all")
    s.add_argument("--seed", type=int, default=1)
    t = sub.add_parser("summarize", help="summarise filled-in labels")
    t.add_argument("labels_a", type=Path)
    t.add_argument("labels_b", type=Path, nargs="?")
    d = sub.add_parser("drafts", help="draft grounded answers with a local model")
    d.add_argument("release", type=Path)
    d.add_argument("labels", type=Path, help="filled-in labels-A.csv")
    d.add_argument("-o", "--outdir", type=Path, required=True)
    d.add_argument("--model", required=True)
    d.add_argument("--kb", type=Path, help="folder of approved knowledge (.md, .txt)")
    d.add_argument("--no-past-tickets", action="store_true", help="don't use the Q&A candidates as sources")
    d.add_argument("--include", nargs="+", default=["yes", "partly"], help="answerable labels to draft for")
    d.add_argument("--top-k", type=int, default=4)
    d.add_argument("--num-ctx", type=int, default=16384)
    d.add_argument("--url", default="http://127.0.0.1:11434")
    g = sub.add_parser("grounded", help="summarise the grounding ratings")
    g.add_argument("grounding", type=Path)
    args = ap.parse_args()
    {"sample": cmd_sample, "summarize": cmd_summarize, "drafts": cmd_drafts, "grounded": cmd_grounded}[args.cmd](args)


if __name__ == "__main__":
    main()
