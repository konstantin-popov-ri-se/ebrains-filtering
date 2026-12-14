# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""RQ1: spam / not spam from several local models, scored against the tickets' spam labels.

    uv run spam_models.py run TICKETS.jsonl [MORE.jsonl ...] --out preds.jsonl            # default models
    uv run spam_models.py run TICKETS.jsonl --models llama3.1:8b,qwen3:4b --n 20 --out smoke.jsonl
    uv run spam_models.py report TICKETS.jsonl [MORE.jsonl ...] --preds preds.jsonl --json rq1.json

Works on tickets.jsonl files only (canonical format, ebrains-agent-code-and-scripts/README.md). No
mail is sent and no Zammad is involved. The only network calls go to the local Ollama service
(ollama-strix-halo: http://127.0.0.1:11434 on the host, http://ollama:11434 from a container on
its network); any other address is refused.

Tickets
  Several files are joined by ref: the spam label and split come from the first file that labels a
  ticket, e-mail header features (API records) from any file. A ticket is evaluated when it is
  labelled (spam, or a final label) and its first customer message arrived with the ticket: sent
  within --arrival-window minutes of input.created_at. Tickets whose original message is missing
  (e.g. created before the mail capture, so input.messages holds only later agent messages) are
  counted and left out, since a model would judge text the helpdesk never got as a first message.

Models (run)
  Each model sees the subject and the first customer message (quoted lines removed, cut at
  --max-chars) and answers {"spam": true|false} under a JSON schema. Temperature 0, fixed seed,
  num_ctx 8192 (the value the spam-filter agents use, so the shared service doesn't reload for a
  different context), thinking off. The score is P(true) from the token log-probabilities, when the
  Ollama version returns them; otherwise the answer itself (0 or 1).
  The service holds one model at a time (OLLAMA_MAX_LOADED_MODELS=1), so a run evicts the spam
  filter's model while it lasts. At the end, --restore-model (default llama3.1:8b) is loaded again
  with num_ctx 8192; --restore-model "" turns that off.
  Predictions are appended to --out (model, ref, label, answer, score, latency; no ticket text) and
  a rerun skips what is already there, so a run can be stopped and continued.

Report
  Per model and split: TP, FP, FN, TN, precision, recall, false-alarm rate with its one-sided 95%
  upper bound (0 false alarms in n legitimate tickets still allows about 3/n), F1, AUC of the score,
  latency. Then two operating points from the score: the model's own answer, and "auto-close" (the
  highest threshold-free recall with no false alarm on train, applied to test).
  Then the RQ1 reference: the header-rule figures of 16 Oct, recomputed on the tickets here that
  have header features (if the numbers match, the data matches the reference run), next to each
  model on the same tickets.

Prints aggregates only (counts, rates, model names). Keep --out with the data, outside git.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import re
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

# Small to large, varying quality / run-time cost. All Ollama library tags, all fit 64 GB shared memory.
DEFAULT_MODELS = [
    "llama3.2:3b",           # Meta, 3B dense: the cheapest reasonable model
    "gemma3:4b",             # Google, 4B dense
    "qwen3:4b",              # Alibaba, 4B dense (thinking off)
    "llama3.1:8b",           # Meta, 8B dense: the spam-filter agents' current model
    "qwen3:8b",              # Alibaba, 8B dense
    "gemma3:12b",            # Google, 12B dense
    "gpt-oss:20b",           # OpenAI open-weight, 21B MoE (3.6B active): fast for its size
    "mistral-small3.2:24b",  # Mistral, 24B dense
    "gemma3:27b",            # Google, 27B dense: the slowest here
    "qwen3:30b",             # Alibaba, 30B MoE (3B active): large but fast
]
PROMPT_VERSION = "spam-v1"
SCORE_VERSION = "logodds-v2"  # unrounded log-probabilities of true/false and their log-odds
SYSTEM = (
    "You screen incoming tickets for the EBRAINS research infrastructure helpdesk. Decide whether the "
    "ticket is spam: spam, phishing, unsolicited marketing or sales offers, scams, or mass mailings. "
    "Any genuine message to the helpdesk is not spam, also an unusual, rambling, angry or badly written "
    "one, a request in another language, an automatic reply or a delivery failure notice. "
    "Answer only with the JSON object."
)
SCHEMA = {"type": "object", "required": ["spam"], "properties": {"spam": {"type": "boolean"}}}
NUM_CTX = 8192
ALLOWED_HOSTS = {"127.0.0.1", "localhost", "::1", "ollama", "host.docker.internal"}

# RQ1 reference (README-data-issues.md, "Spam baseline from headers", 16 Oct 2026; API data only)
REFERENCE = {
    "bulk": {"train": {"tp": 173, "spam": 506, "fp": 2, "legit": 38},
             "test": {"tp": 91, "spam": 214, "fp": 1, "legit": 27}},
    "spf": {"recall": "0.05-0.07", "fp": 0},
    "x_spam_score_auc": {"train": 0.66, "test": 0.68},
}


# ---- tickets ----------------------------------------------------------------------------------
def parse_time(s: str | None) -> datetime | None:
    try:
        return datetime.fromisoformat(s) if s else None
    except ValueError:
        return None


def first_customer(rec: dict) -> dict | None:
    msgs = sorted(rec["input"].get("messages") or [], key=lambda m: m.get("sent_at") or "")
    return next((m for m in msgs if m.get("author_role") == "customer"), None)


def clean(text: str, limit: int) -> str:
    text = re.sub(r"(?m)^>.*$", "", text or "")
    return re.sub(r"\n{3,}", "\n\n", text).strip()[:limit]


def load_tickets(paths: list[Path], window_min: float, max_chars: int) -> tuple[dict[str, dict], collections.Counter]:
    """ref -> {ref, spam, split, channel, text, headers}, and counts of what was left out."""
    raw: dict[str, dict] = {}
    for path in paths:
        for rec in map(json.loads, path.open()):
            t = raw.setdefault(rec["ref"], {"ref": rec["ref"], "spam": None, "split": None, "label_final": False,
                                            "rec": None, "headers": None, "channel": None})
            lab = rec.get("labels")
            if lab and lab.get("spam") is not None and t["spam"] is None:
                t.update(spam=bool(lab["spam"]), split=rec.get("split"), label_final=bool(lab.get("label_final")))
            m = first_customer(rec)
            if m and t["rec"] is None:
                created, sent = parse_time(rec["input"].get("created_at")), parse_time(m.get("sent_at"))
                if created and sent and abs((sent - created).total_seconds()) <= window_min * 60:
                    t["rec"], t["channel"] = rec, rec["input"].get("channel") or "?"
            if m and m.get("email_headers") and not t["headers"]:
                t["headers"] = m["email_headers"]
    out, dropped = {}, collections.Counter()
    for ref, t in raw.items():
        if t["spam"] is None or not (t["spam"] or t["label_final"]):
            continue  # unlabelled, or a legitimate ticket whose group may still change
        cls = "spam" if t["spam"] else "legit"
        if t["rec"] is None:
            dropped[f"no first customer message at creation ({cls})"] += 1
            continue
        m = first_customer(t["rec"])
        text = f"Subject: {t['rec']['input'].get('subject') or ''}\n\nMessage:\n{clean(m.get('body_text'), max_chars)}"
        if len(clean(m.get("body_text"), max_chars)) < 5:
            dropped[f"empty first message ({cls})"] += 1
            continue
        out[ref] = {"ref": ref, "spam": t["spam"], "split": t["split"], "channel": t["channel"],
                    "text": text, "headers": t["headers"]}
    return out, dropped


# ---- Ollama -------------------------------------------------------------------------------------
class Ollama:
    def __init__(self, url: str) -> None:
        if urllib.parse.urlparse(url).hostname not in ALLOWED_HOSTS:
            sys.exit(f"refusing {url}: ticket text goes only to the local Ollama service")
        self.base = url.rstrip("/")

    def call(self, path: str, body: dict | None = None, timeout: int = 900):
        req = urllib.request.Request(f"{self.base}/api/{path}", method="POST" if body is not None else "GET",
                                     headers={"Content-Type": "application/json"},
                                     data=json.dumps(body).encode() if body is not None else None)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def installed(self) -> set[str]:
        return {m["name"] for m in self.call("tags").get("models", [])}

    def placement(self, model: str) -> float | None:
        for m in self.call("ps").get("models", []):
            if model in (m.get("name"), m.get("model")) and m.get("size"):
                return round((m.get("size_vram") or 0) / m["size"], 2)
        return None


def answer_word(token: str) -> str | None:
    """"true", "false" or None for an alternative token at the answer position.

    Models spell the answer differently: "true", " true", "True", '"true', ": true", "true}", or
    only its beginning ("t", "tr", "fa") when the word is split over tokens. Under the schema a
    beginning can only continue as that word, so it counts as that word. Leading spaces, quotes and
    colons are skipped, as is anything up to a colon (a token like '{"spam": true' holding the
    key too); the letters that follow must be a beginning of "true" or "false" ("the" is
    not). Tokens with no letters return None (see spam_score for whitespace)."""
    m = re.match(r"[a-z]+", token.split(":")[-1].lower().lstrip(' "\n\t\r'))
    if not m:
        return None
    w = m.group(0)
    return "true" if "true".startswith(w) else "false" if "false".startswith(w) else None


def logsumexp(v: list[float]) -> float:
    m = max(v)
    return m + math.log(sum(math.exp(u - m) for u in v))


MAX_ANSWER_POSITIONS = 3


def spam_score(resp: dict) -> dict | None:
    """Log-probabilities of the answers true and false, from the top log-probabilities Ollama returns.

    Starts at the first token after the last "spam": key (text a reasoning model writes before the
    answer is skipped). At each position, every alternative that spells true or false (answer_word)
    adds its probability to that answer. If the model chose a token without letters there (a space,
    a line break), the decision is not finished: the path goes on to the next position, whose
    probabilities count multiplied by that token's probability, so
        P(true) = P(" true" at 1) + P(" " at 1) * P("true" at 2).
    It stops at the position where the chosen token is a word. Returns, unrounded:
      lp_true, lp_false  natural log-probabilities (<= 0)
      log_odds           lp_true - lp_false: the score; positive leans to spam
      p_spam             1 / (1 + exp(-log_odds)) = P(true) / (P(true) + P(false))
      p_mass             P(true) + P(false): the share the two allowed answers got
      bounded            "true" or "false" when that answer wasn't among any returned alternatives:
                         its log-probability is then set to the most it can be (the lowest returned
                         alternative on each position of the path), so log_odds is a bound
      answer_token       the token the model chose at the deciding position
      answer_positions   how many positions the decision took (1, or 2 after a leading space)
      n_alternatives     how many alternatives Ollama returned at the deciding position
      alternatives       per position of the path, the returned [token, log-probability] pairs, so
                         the score can be recomputed without asking the model again
    None when the response has no log-probabilities or no "spam" value.
    """
    lps = resp.get("logprobs") or (resp.get("message") or {}).get("logprobs")
    if not isinstance(lps, list) or not lps:
        return None
    text, spans = "", []
    for x in lps:
        tok = x.get("token") or ""
        spans.append((len(text), len(text) + len(tok), x))
        text += tok
    matches = list(re.finditer(r'"spam"\s*:', text))
    if not matches:
        return None
    end = matches[-1].end()
    path = [x for a, b, x in spans if b > end][:MAX_ANSWER_POSITIONS]
    found: dict[str, list[float]] = {"true": [], "false": []}
    bound: list[float] = []  # per position: path log-probability + lowest alternative
    alternatives: list[list] = []
    lp_path, chosen, last = 0.0, None, None
    for x in path:
        alts = [a for a in (x.get("top_logprobs") or [{"token": x.get("token"), "logprob": x.get("logprob")}])
                if isinstance(a.get("logprob"), (int, float))]
        if not alts:
            break
        alternatives.append([[a.get("token") or "", a["logprob"]] for a in alts])
        last = alts
        for a in alts:
            w = answer_word(a.get("token") or "")
            if w:
                found[w].append(lp_path + a["logprob"])
        bound.append(lp_path + min(a["logprob"] for a in alts))
        chosen = x.get("token") or ""
        if answer_word(chosen) or re.search(r"[A-Za-z0-9]", chosen):
            break  # the deciding position (or something that is no answer at all)
        lp = x.get("logprob")
        if not isinstance(lp, (int, float)):
            break
        lp_path += lp  # a space or punctuation: the answer follows on the next position
    if not (found["true"] or found["false"]):
        return None
    bounded = None
    lp_t = logsumexp(found["true"]) if found["true"] else None
    lp_f = logsumexp(found["false"]) if found["false"] else None
    if lp_t is None:
        lp_t, bounded = logsumexp(bound), "true"
    elif lp_f is None:
        lp_f, bounded = logsumexp(bound), "false"
    lo = lp_t - lp_f
    return {"lp_true": lp_t, "lp_false": lp_f, "log_odds": lo,
            "p_spam": 1 / (1 + math.exp(-lo)) if lo > -700 else 0.0,
            "p_mass": math.exp(logsumexp([lp_t, lp_f])), "bounded": bounded,
            "answer_token": chosen, "answer_positions": len(alternatives),
            "n_alternatives": len(last or []), "alternatives": alternatives}


def p_true(resp: dict) -> float | None:
    sc = spam_score(resp)
    return sc["p_spam"] if sc else None


def classify(api: Ollama, model: str, text: str, think_ok: list[bool], num_predict: int = 64,
             top_logprobs: int = 20) -> dict:
    body = {"model": model, "stream": False, "format": SCHEMA,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
            "options": {"temperature": 0, "seed": 1, "num_ctx": NUM_CTX, "num_predict": num_predict},
            "logprobs": True, "top_logprobs": top_logprobs}
    if think_ok[0]:
        body["think"] = False
    try:
        return api.call("chat", body)
    except urllib.error.HTTPError as e:
        if e.code == 400 and think_ok[0]:  # some models (e.g. gpt-oss) don't take think=false
            think_ok[0] = False
            body.pop("think")
            return api.call("chat", body)
        raise


# ---- run ----------------------------------------------------------------------------------------
def stable(ref: str) -> str:
    import hashlib
    return hashlib.sha256(ref.encode()).hexdigest()


def cmd_run(args: argparse.Namespace) -> None:
    api = Ollama(args.url)
    tickets, dropped = load_tickets(args.tickets, args.arrival_window, args.max_chars)
    pool = sorted((t for t in tickets.values() if args.split == "all" or t["split"] == args.split),
                  key=lambda t: stable(t["ref"]))[: args.n]
    print(f"{len(pool)} tickets to classify ({sum(t['spam'] for t in pool)} spam, "
          f"{sum(not t['spam'] for t in pool)} legitimate); left out: "
          + (", ".join(f"{k} {v}" for k, v in sorted(dropped.items())) or "none"))
    done: set[tuple[str, str]] = set()
    if args.out.exists():
        done = {(r["model"], r["ref"]) for r in map(json.loads, args.out.open())
                if r.get("prompt_version") == PROMPT_VERSION and r.get("score_version") == SCORE_VERSION}
    try:
        installed = api.installed()
    except urllib.error.URLError as e:
        sys.exit(f"Ollama not reachable at {args.url}: {e.reason}. Is ollama-strix-halo up (make ps)?")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    print(f"models: {', '.join(models)}")
    print("NOTE: the service holds one model at a time; the spam filter's model is unloaded during the run")

    with args.out.open("a") as out:
        for model in models:
            name = model if ":" in model else f"{model}:latest"
            if name not in installed:
                if not args.pull:
                    print(f"\n== {model}: not installed, skipped (docker compose exec ollama ollama pull {model}, or --pull)")
                    continue
                print(f"\n== {model}: pulling ...", flush=True)
                try:
                    api.call("pull", {"model": model, "stream": False}, timeout=7200)
                except (urllib.error.URLError, TimeoutError) as e:
                    print(f"   pull failed ({getattr(e, 'code', '') or type(e).__name__}): skipped")
                    continue
            todo = [t for t in pool if args.redo or (model, t["ref"]) not in done]
            print(f"\n== {model}: {len(todo)} to classify, {len(pool) - len(todo)} done earlier")
            if not todo:
                continue
            t0 = time.monotonic()
            api.call("chat", {"model": model, "messages": [{"role": "user", "content": "ok"}], "stream": False,
                              "options": {"num_ctx": NUM_CTX, "num_predict": 1}})
            load_s = time.monotonic() - t0
            gpu = api.placement(model)
            print(f"   loaded in {load_s:.0f} s; on GPU: {gpu if gpu is not None else '?'}")
            think_ok, c, lat = [True], collections.Counter(), []
            for i, t in enumerate(todo, 1):
                t1 = time.monotonic()
                resp, answer = {}, None
                for limit in (args.num_predict, args.retry_predict):
                    try:
                        resp = classify(api, model, t["text"], think_ok, limit, args.top_logprobs)
                        answer = json.loads(resp["message"]["content"])["spam"]
                        if not isinstance(answer, bool):
                            raise TypeError
                        break
                    except (urllib.error.URLError, TimeoutError, KeyError, TypeError, json.JSONDecodeError):
                        answer = None
                        # cut off by the output limit (e.g. a model that reasons first): retry once with more room
                        if resp.get("done_reason") != "length" or limit == args.retry_predict:
                            break
                        c["retried with more output tokens"] += 1
                if answer is None:
                    c["invalid"] += 1
                dt = time.monotonic() - t1
                lat.append(dt)
                sc = spam_score(resp) if answer is not None else None
                if answer is not None:
                    c["score from log-probabilities" if sc else "score from the answer only"] += 1
                    if sc and sc["bounded"]:
                        c[f"bounded ({sc['bounded']} not among the alternatives)"] += 1
                if sc:
                    c[f"answer token {sc['answer_token']!r}"] += 1
                    c[f"answer over {sc['answer_positions']} positions"] += sc["answer_positions"] > 1
                if sc is None:
                    sc = {"lp_true": None, "lp_false": None, "log_odds": None, "p_mass": None, "bounded": None,
                          "answer_token": None, "answer_positions": None, "n_alternatives": None,
                          "alternatives": None, "p_spam": float(answer) if answer is not None else None}
                c["hit num_ctx"] += answer is not None and (resp.get("prompt_eval_count") or 0) >= NUM_CTX - 1
                out.write(json.dumps({"model": model, "prompt_version": PROMPT_VERSION, "score_version": SCORE_VERSION,
                                      "ref": t["ref"], "split": t["split"], "expected_spam": t["spam"],
                                      "pred_spam": answer, **sc, "latency_s": round(dt, 3),
                                      "done_reason": resp.get("done_reason"),
                                      "eval_count": resp.get("eval_count") if answer is not None else None,
                                      "prompt_tokens": resp.get("prompt_eval_count") if answer is not None else None,
                                      "gpu_share": gpu}) + "\n")
                out.flush()
                if i == 20 or i % 200 == 0:
                    per = statistics.median(lat)
                    print(f"   {i}/{len(todo)}: {per:.2f} s per ticket, ~{per * (len(todo) - i) / 60:.0f} min left")
            print(f"   done in {(time.monotonic() - t0) / 60:.1f} min; " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    if args.restore_model:
        try:
            api.call("chat", {"model": args.restore_model, "messages": [{"role": "user", "content": "ok"}],
                              "stream": False, "options": {"num_ctx": NUM_CTX, "num_predict": 1}})
            print(f"\nreloaded {args.restore_model} (num_ctx {NUM_CTX}) for the spam filter")
        except Exception as e:  # never fail the run on this
            print(f"\ncould not reload {args.restore_model}: {type(e).__name__}")
    print(f"predictions: {args.out}\nnext: uv run spam_models.py report {' '.join(map(str, args.tickets))} --preds {args.out}")


# ---- report -------------------------------------------------------------------------------------
def binom_cdf(k: int, n: int, p: float) -> float:
    if p <= 0:
        return 1.0
    if p >= 1:
        return 0.0 if k < n else 1.0
    lp, lq = math.log(p), math.log1p(-p)
    return sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq)
               for i in range(k + 1))


def upper95(k: int, n: int) -> float | None:
    """One-sided 95% Clopper-Pearson upper bound for k events in n."""
    if n == 0:
        return None
    if k >= n:
        return 1.0
    lo, hi = k / n, 1.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if binom_cdf(k, n, mid) > 0.05 else (lo, mid)
    return round(hi, 4)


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
        avg = (i + j + 1) / 2  # average 1-based rank of the tie group
        rank_sum += avg * sum(y for _, y in ranked[i:j])
        i = j
    return round((rank_sum - pos * (pos + 1) / 2) / (pos * neg), 3)


def confusion(pairs: list[tuple[bool, bool]]) -> dict:
    tp = sum(p and y for p, y in pairs)
    fp = sum(p and not y for p, y in pairs)
    fn = sum(not p and y for p, y in pairs)
    tn = len(pairs) - tp - fp - fn
    spam, legit = tp + fn, fp + tn
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / spam if spam else None
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(prec, 3) if prec is not None else None,
            "recall": round(rec, 3) if rec is not None else None,
            "fa_rate": round(fp / legit, 4) if legit else None, "fa_upper95": upper95(fp, legit),
            "f1": round(2 * prec * rec / (prec + rec), 3) if prec and rec else None}


def score_of(r: dict) -> float:
    """Ranking score: the log-odds when recorded (no saturation), else the log-odds of p_spam (older runs)."""
    if r.get("log_odds") is not None:
        return r["log_odds"]
    p = min(1 - 1e-6, max(1e-6, r["p_spam"]))
    return math.log(p / (1 - p))


def bulk(h: dict) -> bool:
    return bool(h.get("list_unsubscribe") or h.get("list_id") or h.get("precedence") in ("bulk", "list", "junk"))


def spf_fail(h: dict) -> bool:
    return h.get("spf") in ("fail", "softfail")


def f(v) -> str:
    return "-" if v is None else (f"{v:.3f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v))


def cmd_report(args: argparse.Namespace) -> None:
    tickets, dropped = load_tickets(args.tickets, args.arrival_window, args.max_chars)
    preds: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    for r in map(json.loads, args.preds.open()):
        if r.get("prompt_version") == PROMPT_VERSION and r["ref"] in tickets:
            preds[r["model"]][r["ref"]] = r
    splits = sorted({t["split"] for t in tickets.values() if t["split"]}) + ["all"]
    out: dict = {"left_out": dict(dropped), "models": {}, "reference": REFERENCE, "header_rules": {}}

    print("1. tickets")
    for s in splits:
        ts = [t for t in tickets.values() if s == "all" or t["split"] == s]
        ch = collections.Counter(t["channel"] for t in ts)
        print(f"   {s:<5} {len(ts):>5} ({sum(t['spam'] for t in ts)} spam, {sum(not t['spam'] for t in ts)} legitimate); "
              f"with header features {sum(bool(t['headers']) for t in ts)}; channels: "
              + ", ".join(f"{k} {v}" for k, v in ch.most_common()))
    print("   left out: " + (", ".join(f"{k} {v}" for k, v in sorted(dropped.items())) or "none"))

    print("\n2. models vs the spam label (the model's own answer)")
    hdr = (f"   {'model':<22} {'split':<5} {'n':>5} {'TP':>5} {'FP':>4} {'FN':>5} {'TN':>5} {'prec':>6} {'recall':>6} "
           f"{'FA rate':>7} {'FA≤95%':>7} {'F1':>6} {'AUC':>6} {'inv':>4} {'s/tkt':>6} {'GPU':>4}")
    print(hdr)
    for model, rows in preds.items():
        res = out["models"][model] = {}
        for s in splits:
            rs = [r for r in rows.values() if s == "all" or r["split"] == s]
            if not rs:
                continue
            valid = [r for r in rs if r["pred_spam"] is not None]
            c = confusion([(r["pred_spam"], r["expected_spam"]) for r in valid])
            c["auc"] = auc([(score_of(r), r["expected_spam"]) for r in valid])
            c["n"], c["invalid"] = len(rs), len(rs) - len(valid)
            c["latency_median_s"] = round(statistics.median(r["latency_s"] for r in rs), 2)
            c["gpu_share"] = next((r.get("gpu_share") for r in rs if r.get("gpu_share") is not None), None)
            c["score_from_logprobs"] = sum(r.get("log_odds") is not None or r["p_spam"] not in (0.0, 1.0, None)
                                           for r in valid)
            res[s] = c
            print(f"   {model[:22]:<22} {s:<5} {c['n']:>5} {c['tp']:>5} {c['fp']:>4} {c['fn']:>5} {c['tn']:>5} "
                  f"{f(c['precision']):>6} {f(c['recall']):>6} {f(c['fa_rate']):>7} {f(c['fa_upper95']):>7} "
                  f"{f(c['f1']):>6} {f(c['auc']):>6} {c['invalid']:>4} {c['latency_median_s']:>6} "
                  f"{f(c['gpu_share']):>4}")
    print("   FA rate = legitimate tickets flagged / legitimate tickets; FA≤95% = upper bound of that rate; "
          "inv = invalid answers (not counted)")

    if "train" in splits and "test" in splits:
        print("\n3. auto-close point: the score threshold with the most spam and no false alarm on train, applied to test")
        print(f"   {'model':<22} {'log-odds':>8} {'train TP/spam':>14} {'test TP':>8} {'test FP':>8} {'recall':>7} {'FA≤95%':>7}")
        for model, rows in preds.items():
            tr = [(score_of(r), r["expected_spam"]) for r in rows.values() if r["split"] == "train" and r["p_spam"] is not None]
            te = [(score_of(r), r["expected_spam"]) for r in rows.values() if r["split"] == "test" and r["p_spam"] is not None]
            if not tr or not te:
                continue
            max_legit = max((p for p, y in tr if not y), default=-1.0)
            thr = next((p for p in sorted({p for p, y in tr if y and p > max_legit})), None)
            if thr is None:
                print(f"   {model[:22]:<22} no threshold catches spam without a false alarm on train")
                continue
            ctr = confusion([(p >= thr, y) for p, y in tr])
            cte = confusion([(p >= thr, y) for p, y in te])
            out["models"][model]["auto_close"] = {"threshold": thr, "train": ctr, "test": cte}
            print(f"   {model[:22]:<22} {thr:>8.3f} {ctr['tp']:>6}/{ctr['tp'] + ctr['fn']:<7} {cte['tp']:>8} "
                  f"{cte['fp']:>8} {f(cte['recall']):>7} {f(cte['fa_upper95']):>7}")
        print("   with only answer-based scores (0/1) the threshold can't move: update the Ollama image for logprobs")

    print("\n4. RQ1 reference (header rules, 16 Oct, API data) vs. this data and the models, on tickets with header features")
    print(f"   {'':<34} {'split':<5} {'spam caught':>14} {'recall':>7} {'false alarms':>14}")
    for s in ("train", "test"):
        ref = REFERENCE["bulk"][s]
        print(f"   {'reference: bulk-mail headers':<34} {s:<5} {ref['tp']:>6}/{ref['spam']:<7} "
              f"{ref['tp'] / ref['spam']:>7.3f} {ref['fp']:>6}/{ref['legit']:<7}")
        hs = [t for t in tickets.values() if t["headers"] and t["split"] == s]
        if not hs:
            print(f"   (no tickets with header features in {s}: pass the API tickets.jsonl too)")
            continue
        for name, rule in (("this data: bulk-mail headers", bulk), ("this data: SPF fail/softfail", spf_fail)):
            c = confusion([(rule(t["headers"]), t["spam"]) for t in hs])
            out["header_rules"].setdefault(name, {})[s] = c
            print(f"   {name:<34} {s:<5} {c['tp']:>6}/{c['tp'] + c['fn']:<7} {f(c['recall']):>7} "
                  f"{c['fp']:>6}/{c['fp'] + c['tn']:<7}")
        sc = [(t["headers"]["x_spam_score"], t["spam"]) for t in hs if t["headers"].get("x_spam_score") is not None]
        print(f"   {'X-Spam-Score AUC':<34} {s:<5} reference {REFERENCE['x_spam_score_auc'][s]}, this data {f(auc(sc))}")
        for model, rows in preds.items():
            rs = [rows[t["ref"]] for t in hs if t["ref"] in rows and rows[t["ref"]]["pred_spam"] is not None]
            if rs:
                c = confusion([(r["pred_spam"], r["expected_spam"]) for r in rs])
                both = confusion([(r["pred_spam"] or bulk(tickets[r["ref"]]["headers"]), r["expected_spam"]) for r in rs])
                out["models"][model].setdefault("with_headers", {})[s] = {"model": c, "model_or_bulk": both}
                print(f"   {model[:34]:<34} {s:<5} {c['tp']:>6}/{c['tp'] + c['fn']:<7} {f(c['recall']):>7} "
                      f"{c['fp']:>6}/{c['fp'] + c['tn']:<7}")
                print(f"   {('  ' + model + ' or bulk')[:34]:<34} {s:<5} {both['tp']:>6}/{both['tp'] + both['fn']:<7} "
                      f"{f(both['recall']):>7} {both['fp']:>6}/{both['fp'] + both['tn']:<7}")
    print(f"   SPF reference: recall {REFERENCE['spf']['recall']}, {REFERENCE['spf']['fp']} false alarms")

    if args.csv:
        with args.csv.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["model", "split", "n", "tp", "fp", "fn", "tn", "precision", "recall", "fa_rate", "fa_upper95",
                        "f1", "auc", "invalid", "latency_median_s", "gpu_share"])
            for model, res in out["models"].items():
                for s in splits:
                    if s in res:
                        c = res[s]
                        w.writerow([model, s, c["n"], c["tp"], c["fp"], c["fn"], c["tn"], c["precision"], c["recall"],
                                    c["fa_rate"], c["fa_upper95"], c["f1"], c["auc"], c["invalid"],
                                    c["latency_median_s"], c["gpu_share"]])
        print(f"\ntable: {args.csv}")
    if args.json:
        args.json.write_text(json.dumps(out, indent=2) + "\n")
        print(f"results: {args.json}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "report"):
        p = sub.add_parser(name)
        p.add_argument("tickets", type=Path, nargs="+", help="tickets.jsonl file(s), joined by ref")
        p.add_argument("--arrival-window", type=float, default=10,
                       help="minutes between ticket creation and its first customer message (default %(default)s)")
        p.add_argument("--max-chars", type=int, default=6000, help="cut the message here (default %(default)s)")
    r = sub.choices["run"]
    r.add_argument("--out", type=Path, required=True, help="predictions file (appended; no ticket text)")
    r.add_argument("--models", default=",".join(DEFAULT_MODELS))
    r.add_argument("--split", choices=["train", "test", "all"], default="all")
    r.add_argument("--n", type=int, help="at most this many tickets (same ones for every model)")
    r.add_argument("--pull", action="store_true", help="pull models that aren't installed")
    r.add_argument("--redo", action="store_true",
                   help="classify tickets again even if done; the report uses the latest prediction per ticket")
    r.add_argument("--num-predict", type=int, default=64, help="output tokens per answer (default %(default)s)")
    r.add_argument("--top-logprobs", type=int, default=20,
                   help="alternatives per output token to request (default %(default)s, Ollama's maximum)")
    r.add_argument("--retry-predict", type=int, default=1024,
                   help="output tokens for one retry when an answer was cut off (default %(default)s)")
    r.add_argument("--restore-model", default="llama3.1:8b", help='reload this model at the end ("" = no)')
    r.add_argument("--url", default="http://127.0.0.1:11434")
    p = sub.choices["report"]
    p.add_argument("--preds", type=Path, required=True)
    p.add_argument("--csv", type=Path, help="per model and split, as CSV")
    p.add_argument("--json", type=Path)
    args = ap.parse_args()
    cmd_run(args) if args.cmd == "run" else cmd_report(args)


if __name__ == "__main__":
    main()
