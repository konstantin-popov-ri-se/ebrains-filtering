# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""A spam score per ticket from a local model, for the RQ1 trade-off curve (eval/spam_tradeoff.py).

    uv run eval/spam_llm_score.py RELEASE --model qwen3-coder:30b --out spam-scores.jsonl
    uv run eval/spam_llm_score.py RELEASE --model qwen3:4b --limit 20 --out smoke.jsonl   # a smoke test

eval/model_compare.py gives a yes/no answer on a balanced sample (half spam). A trade-off curve
needs more: a score per ticket, so the threshold can move, and every labelled ticket, so false
alarms are counted against the real share of legitimate tickets. For each labelled ticket with a
customer message (spam, or a final label) in --split, the model sees the subject and the first
customer message, and answers {"spam": true|false} under a schema. The score is the probability
of "true" at that position, from the token log-probabilities Ollama returns (renormalised over
true and false). Without log-probabilities, the score falls back to --samples runs at
temperature 1 (the share answering true), or with --samples 0 to the answer itself (0 or 1).

Same settings as model_compare.py: local Ollama only, temperature 0, fixed seed, explicit
num_ctx, thinking off. Re-running continues where it stopped (refs already in --out are
skipped). --out holds refs, labels and scores, no text: keep it with the data, outside git.
Prints counts only.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import re
import sys
import time
import urllib.error
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_compare import first_customer_text, ollama  # noqa: E402

PROMPT_VERSION = "spam-score-v1 (spam only, no few-shot)"
SYSTEM = (
    "You screen tickets for the EBRAINS research infrastructure helpdesk. Decide whether the ticket "
    "is spam: spam, phishing, unsolicited marketing, scams or mass mailings. Any genuine request is "
    "not spam, also an unusual, rambling or badly written one, an automatic reply or a bounce. "
    "Answer only with the JSON object."
)
SCHEMA = {"type": "object", "required": ["spam"], "properties": {"spam": {"type": "boolean"}}}
SAMPLE_OPTIONS = {"temperature": 1.0, "top_p": 1.0, "top_k": 100, "min_p": 0.0}


def p_true_from_logprobs(resp: dict) -> float | None:
    """P(true) / (P(true) + P(false)) at the first token of the "spam" value, if Ollama gave logprobs."""
    lps = resp.get("logprobs") or (resp.get("message") or {}).get("logprobs")
    if not isinstance(lps, list) or not lps:
        return None
    text, spans = "", []
    for x in lps:
        tok = x.get("token") or ""
        spans.append((len(text), len(text) + len(tok), x))
        text += tok
    m = re.search(r'"spam"\s*:\s*', text)
    if not m:
        return None
    start = m.end()
    tok = next((x for a, b, x in spans if a <= start < b), None)
    if tok is None:  # the value starts exactly at a token boundary after the match
        tok = next((x for a, b, x in spans if a >= start), None)
    if tok is None:
        return None
    alts = tok.get("top_logprobs") or [{"token": tok.get("token"), "logprob": tok.get("logprob")}]
    mass = {"t": 0.0, "f": 0.0}
    for alt in alts:
        frag = (alt.get("token") or "").split(":")[-1].strip().strip('"').lower()
        lp = alt.get("logprob")
        if frag[:1] in mass and isinstance(lp, (int, float)):
            mass[frag[:1]] += math.exp(lp)
    total = mass["t"] + mass["f"]
    return round(mass["t"] / total, 4) if total else None


def items(path: Path, split: str) -> list[dict]:
    out = []
    for r in map(json.loads, path.open()):
        lab = r.get("labels")
        if not lab or lab.get("spam") is None or not (lab.get("spam") or lab.get("label_final")):
            continue
        if split != "all" and r.get("split") != split:
            continue
        if not first_customer_text(r, 10):
            continue
        out.append(r)
    return sorted(out, key=lambda r: r["ref"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("release", type=Path, help="release folder or a tickets.jsonl")
    ap.add_argument("--model", required=True, help="Ollama model tag")
    ap.add_argument("--out", type=Path, required=True, help="scores (refs, labels, scores; no text), appended")
    ap.add_argument("--split", choices=["train", "test", "all"], default="all")
    ap.add_argument("--limit", type=int, help="score at most this many new tickets")
    ap.add_argument("--samples", type=int, default=0,
                    help="runs at temperature 1 when Ollama returns no log-probabilities (default: %(default)s)")
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--max-chars", type=int, default=6000)
    ap.add_argument("--url", default="http://127.0.0.1:11434")
    args = ap.parse_args()

    if urllib.parse.urlparse(args.url).hostname not in ("127.0.0.1", "localhost", "::1", "host.docker.internal"):
        sys.exit(f"refusing {args.url}: ticket text goes only to a local model server")
    path = args.release / "tickets.jsonl" if args.release.is_dir() else args.release
    done = set()
    if args.out.exists():
        done = {row["ref"] for row in map(json.loads, args.out.open())
                if row.get("model") == args.model and row.get("prompt_version") == PROMPT_VERSION}
    todo = [r for r in items(path, args.split) if r["ref"] not in done][: args.limit]
    print(f"{len(todo)} tickets to score ({sum(bool(r['labels']['spam']) for r in todo)} spam); "
          f"{len(done)} scored earlier with this model and prompt")

    c: collections.Counter = collections.Counter()
    t_start = time.monotonic()
    with args.out.open("a") as out:
        for n, r in enumerate(todo, 1):
            user = f"Subject: {r['input'].get('subject') or ''}\n\nMessage:\n{first_customer_text(r, args.max_chars)}"
            body = {"model": args.model, "stream": False, "think": False, "format": SCHEMA,
                    "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                    "options": {"temperature": 0, "seed": 1, "num_ctx": args.num_ctx},
                    "logprobs": True, "top_logprobs": 5}
            try:
                resp = ollama(args.url, "chat", body)
                pred = bool(json.loads(resp["message"]["content"])["spam"])
            except (urllib.error.URLError, TimeoutError, KeyError, TypeError, json.JSONDecodeError):
                c["failed"] += 1
                continue
            c["prompts_hitting_num_ctx"] += (resp.get("prompt_eval_count") or 0) >= args.num_ctx - 1
            p, source = p_true_from_logprobs(resp), "logprobs"
            if p is None and args.samples:
                votes = 0
                for s in range(args.samples):
                    try:
                        rs = ollama(args.url, "chat", {**body, "logprobs": False, "top_logprobs": None,
                                                       "options": {**SAMPLE_OPTIONS, "seed": 100 + s,
                                                                   "num_ctx": args.num_ctx}})
                        votes += bool(json.loads(rs["message"]["content"])["spam"])
                    except Exception:  # a failed sample counts as "not spam"
                        c["sample_failed"] += 1
                p, source = round(votes / args.samples, 4), "sampled"
            if p is None:
                p, source = float(pred), "answer"
            c[f"score from {source}"] += 1
            out.write(json.dumps({"model": args.model, "prompt_version": PROMPT_VERSION, "ref": r["ref"],
                                  "split": r.get("split"), "expected_spam": bool(r["labels"]["spam"]),
                                  "pred_spam": pred, "p_spam": p, "score_source": source}) + "\n")
            out.flush()
            if n % 100 == 0:
                print(f"  {n}/{len(todo)} ({(time.monotonic() - t_start) / n:.1f} s per ticket)")
    try:
        ollama(args.url, "generate", {"model": args.model, "keep_alive": 0})
    except Exception:
        pass
    print("done: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())) + f"; scores in {args.out}")
    if c["score from answer"]:
        print("NOTE: some scores are the bare answer (0 or 1), so the curve has only one point for them; "
              "update Ollama for log-probabilities, or use --samples 10")


if __name__ == "__main__":
    main()
