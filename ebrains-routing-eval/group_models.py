# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Route legitimate tickets to support groups with several local models, given the group descriptions.

    uv run group_models.py TICKETS.jsonl [MORE.jsonl ...] --groups-file GROUPS --out preds.jsonl
    uv run group_models.py TICKETS.jsonl --groups-file GROUPS --models qwen3:4b --n 20 --out smoke.jsonl

Works on tickets.jsonl files only (canonical format, ebrains-agent-code-and-scripts/README.md). No
mail, no Zammad. The only network calls go to the local Ollama service (ollama-strix-halo:
http://127.0.0.1:11434 on the host, http://ollama:11434 from a container on its network); any
other address is refused.

Tickets
  Several files are joined by ref; labels and split come from the first file that labels a ticket.
  A ticket is classified when it is legitimate (labels.spam false), its label is final (closed or
  merged, so its group won't change), it has a destination, and its first customer message arrived
  with the ticket (sent within --arrival-window minutes of input.created_at). Tickets whose
  original message is missing (like ex0.json) are counted and left out. No cap per subject: every
  "Request to validate an institution" form counts (group_report.py separates templates).

Groups (--groups-file, kept outside git)
  One group per line, "Group name: description"; lines starting with # are ignored. The model is
  offered every group in the file plus every destination found in the data (those without a
  description by name only). A name that differs from a data name only in case is taken in the
  data's spelling. --only-described offers only the file's groups (plus --keep-group); tickets whose
  group is then not offered are still classified and counted as unreachable.

Models
  Each model sees the group list, the subject and the first customer message (quoted lines removed,
  cut at --max-chars) and answers {"group": "<name>"} under a JSON schema whose enum is the offered
  groups. Temperature 0, fixed seed, num_ctx 8192 (as the spam-filter agents, so the shared service
  doesn't reload), thinking off where the model allows it. Answers cut off by the output limit are
  retried once with --retry-predict tokens.
  From the token log-probabilities (top --top-logprobs alternatives per token) the script derives
  a probability per group along the answer: at each position of the group name, an alternative that
  leaves only one group possible gives that group P(path so far) * P(alternative). So p_chosen is
  the model's probability for its own answer (its confidence), and the runner-up is the group with
  the next-highest probability. Alternatives still shared by several groups (e.g. "Access") are not
  attributed; p_mass is the share attributed in all. Each row keeps the returned alternatives along
  the answer, so the probabilities can be recomputed without asking the model again.

  The service holds one model at a time: a run evicts the spam filter's model; at the end
  --restore-model (default llama3.1:8b) is loaded again with num_ctx 8192 ("" = don't).

Output (--out, appended; keep it with the data, outside git): per model and ticket the ref, split,
expected group, answer, group probabilities, latency, token counts, GPU share, and a 12-character
hash of the subject (to recognise form templates; not reversible to text for free-form subjects,
but a known form title can be matched). No ticket text. A rerun skips what is already there for the
same prompt and groups file, so a run can be stopped and continued; --redo classifies again.
Prints aggregates only.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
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

# Small to large, as in RQ1 (ebrains-rq-eval/spam_models.py). All fit 64 GB shared memory.
DEFAULT_MODELS = [
    "llama3.2:3b",           # Meta, 3B dense
    "gemma3:4b",             # Google, 4B dense
    "qwen3:4b",              # Alibaba, 4B dense (thinking off)
    "llama3.1:8b",           # Meta, 8B dense: the spam-filter agents' current model
    "qwen3:8b",              # Alibaba, 8B dense
    "gemma3:12b",            # Google, 12B dense
    "gpt-oss:20b",           # OpenAI open-weight, 21B MoE (3.6B active)
    "mistral-small3.2:24b",  # Mistral, 24B dense
    "gemma3:27b",            # Google, 27B dense
    "qwen3:30b",             # Alibaba, 30B MoE (3B active)
]
PROMPT_VERSION = "route-v1"
SYSTEM = (
    "You route tickets for the EBRAINS research infrastructure helpdesk. Read the ticket and choose the "
    "one support group that should handle it, from the list of groups and their descriptions. Groups "
    "without a description are chosen only when the ticket clearly is about what their name says. "
    "Answer only with the JSON object."
)
NUM_CTX = 8192
ALLOWED_HOSTS = {"127.0.0.1", "localhost", "::1", "ollama", "host.docker.internal"}
MAX_ANSWER_POSITIONS = 24


# ---- tickets ----------------------------------------------------------------------------------
def parse_time(s: str | None) -> datetime | None:
    try:
        return datetime.fromisoformat(s) if s else None
    except ValueError:
        return None


def first_customer(rec: dict) -> dict | None:
    msgs = sorted(rec["input"].get("messages") or [], key=lambda m: m.get("sent_at") or "")
    return next((m for m in msgs if m.get("author_role") == "customer"), None)


def clean(text: str | None, limit: int) -> str:
    text = re.sub(r"(?m)^>.*$", "", text or "")
    return re.sub(r"\n{3,}", "\n\n", text).strip()[:limit]


def subject_hash(subject: str | None) -> str:
    norm = re.sub(r"\s+", " ", (subject or "").strip().lower())
    return hashlib.sha256(norm.encode()).hexdigest()[:12]


def load_tickets(paths: list[Path], window_min: float, max_chars: int) -> tuple[dict[str, dict], collections.Counter]:
    """ref -> {ref, group, split, text, subject_hash} for legitimate, final, routable tickets; and what was left out."""
    raw: dict[str, dict] = {}
    for path in paths:
        for rec in map(json.loads, path.open()):
            t = raw.setdefault(rec["ref"], {"lab": None, "split": None, "rec": None})
            lab = rec.get("labels")
            if lab and lab.get("spam") is not None and t["lab"] is None:
                t["lab"], t["split"] = lab, rec.get("split")
            m = first_customer(rec)
            if m and t["rec"] is None:
                created, sent = parse_time(rec["input"].get("created_at")), parse_time(m.get("sent_at"))
                if created and sent and abs((sent - created).total_seconds()) <= window_min * 60:
                    t["rec"] = rec
    out, dropped = {}, collections.Counter()
    for ref, t in raw.items():
        lab = t["lab"]
        if lab is None:
            dropped["unlabelled"] += 1
            continue
        if lab.get("spam"):
            continue  # spam is RQ1's business; not counted here
        if not lab.get("label_final"):
            dropped["label not final (open ticket)"] += 1
            continue
        if not lab.get("destination"):
            dropped["no destination"] += 1
            continue
        if t["rec"] is None:
            dropped["no first customer message at creation"] += 1
            continue
        body = clean(first_customer(t["rec"]).get("body_text"), max_chars)
        if len(body) < 5:
            dropped["empty first message"] += 1
            continue
        subj = t["rec"]["input"].get("subject") or ""
        out[ref] = {"ref": ref, "group": lab["destination"], "split": t["split"],
                    "text": f"Subject: {subj}\n\nMessage:\n{body}", "subject_hash": subject_hash(subj)}
    return out, dropped


# ---- groups -----------------------------------------------------------------------------------
def read_groups_file(path: Path) -> tuple[dict[str, str], str]:
    """name -> description (possibly empty), in file order; and the file's short SHA-256."""
    raw = path.read_bytes()
    groups: dict[str, str] = {}
    for line in raw.decode("utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        name, _, desc = s.partition(":")
        groups[name.strip()] = desc.strip()
    return groups, hashlib.sha256(raw).hexdigest()[:12]


def offered_groups(described: dict[str, str], data_groups: set[str], only_described: bool,
                   keep: list[str]) -> tuple[dict[str, str], list[str]]:
    """Groups to offer (name -> description, data spelling), and notes on name matching."""
    by_lower = {g.lower(): g for g in data_groups}
    offer: dict[str, str] = {}
    notes = []
    for name, desc in described.items():
        real = name if name in data_groups else by_lower.get(name.lower(), name)
        if real != name:
            notes.append(f"{name!r} in the groups file taken as {real!r} (the data's spelling)")
        elif name not in data_groups and name != "Spam":
            notes.append(f"{name!r} is in the groups file but no ticket here has it")
        offer[real] = desc
    extra = sorted(data_groups - set(offer))
    if only_described:
        keep_real = [by_lower.get(k.lower(), k) for k in keep]
        for k in keep_real:
            offer.setdefault(k, "")
        notes.append(f"--only-described: not offered: {', '.join(g for g in extra if g not in keep_real) or '-'}")
    else:
        for g in extra:
            offer[g] = ""
    return offer, notes


def group_list(offer: dict[str, str]) -> str:
    return "\n".join(f"- {g}: {d}" if d else f"- {g}" for g, d in offer.items())


# ---- Ollama -----------------------------------------------------------------------------------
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


def logsumexp(v: list[float]) -> float:
    m = max(v)
    return m + math.log(sum(math.exp(u - m) for u in v))


def consistent(candidate: str, groups: list[str]) -> list[str]:
    """Groups a (partial) value can still become; a closing quote ends the value."""
    if '"' in candidate:
        value = candidate.split('"', 1)[0]
        return [g for g in groups if g == value]
    return [g for g in groups if g.startswith(candidate)]


def first_value_part(token: str) -> str:
    """At the first position, a token may still hold the key, colon, space or opening quote."""
    return token.rsplit(":", 1)[-1].lstrip(' \t\n\r"')


def group_probs(resp: dict, groups: list[str]) -> dict | None:
    """Probability per group from the log-probabilities along the answer (see the module doc).

    Walks the tokens of the "group" value. At each position every returned alternative is appended
    to the value so far; if exactly one group is still possible, that group gets P(path) * P(alt).
    The chosen token extends the path; the walk stops when the chosen path leaves one group (or
    none). Returns probs (group -> probability, unrounded), p_chosen, p_mass (sum of probs),
    chosen (the group the path leads to), positions, alternatives (per position, [token, logprob]
    pairs as returned). None without log-probabilities or a "group" key.
    """
    lps = resp.get("logprobs") or (resp.get("message") or {}).get("logprobs")
    if not isinstance(lps, list) or not lps:
        return None
    text, spans = "", []
    for x in lps:
        tok = x.get("token") or ""
        spans.append((len(text), len(text) + len(tok), x))
        text += tok
    keys = list(re.finditer(r'"group"\s*:', text))
    if not keys:
        return None
    end = keys[-1].end()
    path = [x for a, b, x in spans if b > end][:MAX_ANSWER_POSITIONS]
    found: dict[str, list[float]] = collections.defaultdict(list)
    alternatives: list[list] = []
    prefix, lp_path, chosen_group, first = "", 0.0, None, True
    for x in path:
        alts = [a for a in (x.get("top_logprobs") or [{"token": x.get("token"), "logprob": x.get("logprob")}])
                if isinstance(a.get("logprob"), (int, float))]
        lp_chosen = x.get("logprob")
        if not alts or not isinstance(lp_chosen, (int, float)):
            break
        alternatives.append([[a.get("token") or "", a["logprob"]] for a in alts])
        ext = (lambda t: first_value_part(t)) if first else (lambda t: t)
        chosen_tok = x.get("token") or ""
        if chosen_tok not in {a.get("token") for a in alts}:  # the chosen token is always on the path
            alts = alts + [{"token": chosen_tok, "logprob": lp_chosen}]
        for a in alts:
            tok = a.get("token") or ""
            if tok == chosen_tok:
                continue
            cand = prefix + ext(tok)
            if cand and not (first and not ext(tok)):
                m = consistent(cand, groups)
                if len(m) == 1:
                    found[m[0]].append(lp_path + a["logprob"])
        cand = prefix + ext(chosen_tok)
        if first and not cand:  # a space or the opening quote alone: the value starts on the next position
            lp_path += lp_chosen
            continue
        first = False
        lp_path += lp_chosen
        m = consistent(cand, groups)
        if len(m) == 1:
            found[m[0]].append(lp_path)
            chosen_group = m[0]
            break
        if not m:
            break
        prefix = cand
    if not found:
        return None
    probs = {g: math.exp(logsumexp(v)) for g, v in found.items()}
    return {"probs": probs, "p_chosen": probs.get(chosen_group) if chosen_group else None,
            "p_mass": sum(probs.values()), "chosen": chosen_group, "positions": len(alternatives),
            "alternatives": alternatives}


def classify(api: Ollama, model: str, system: str, user: str, schema: dict, think_ok: list[bool],
             num_predict: int, top_logprobs: int) -> dict:
    body = {"model": model, "stream": False, "format": schema,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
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


def stable(ref: str) -> str:
    return hashlib.sha256(ref.encode()).hexdigest()


# ---- run --------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tickets", type=Path, nargs="+", help="tickets.jsonl file(s), joined by ref")
    ap.add_argument("--groups-file", type=Path, required=True,
                    help='group descriptions, "Group name: description" per line (kept outside git)')
    ap.add_argument("--out", type=Path, required=True, help="predictions file (appended; no ticket text)")
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--split", choices=["train", "test", "all"], default="all")
    ap.add_argument("--n", type=int, help="at most this many tickets (the same ones for every model)")
    ap.add_argument("--only-described", action="store_true", help="offer only the groups in the groups file")
    ap.add_argument("--keep-group", action="append", default=[], help="with --only-described: offer this group too")
    ap.add_argument("--arrival-window", type=float, default=10,
                    help="minutes between ticket creation and its first customer message (default %(default)s)")
    ap.add_argument("--max-chars", type=int, default=6000, help="cut the message here (default %(default)s)")
    ap.add_argument("--pull", action="store_true", help="pull models that aren't installed")
    ap.add_argument("--redo", action="store_true", help="classify tickets again even if done (the report uses the latest)")
    ap.add_argument("--num-predict", type=int, default=64, help="output tokens per answer (default %(default)s)")
    ap.add_argument("--retry-predict", type=int, default=1024,
                    help="output tokens for one retry when an answer was cut off (default %(default)s)")
    ap.add_argument("--top-logprobs", type=int, default=20, help="alternatives per output token (default %(default)s)")
    ap.add_argument("--restore-model", default="llama3.1:8b", help='reload this model at the end ("" = no)')
    ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--dry-run", action="store_true", help="show counts and the group list size, call no model")
    args = ap.parse_args()

    api = Ollama(args.url)
    described, digest = read_groups_file(args.groups_file)
    tickets, dropped = load_tickets(args.tickets, args.arrival_window, args.max_chars)
    offer, notes = offered_groups(described, {t["group"] for t in tickets.values()}, args.only_described, args.keep_group)
    groups = list(offer)
    variant = "described-only" if args.only_described else "all-groups"
    schema = {"type": "object", "required": ["group"],
              "properties": {"group": {"type": "string", "enum": groups}}}
    glist = group_list(offer)

    pool = sorted((t for t in tickets.values() if args.split == "all" or t["split"] == args.split),
                  key=lambda t: stable(t["ref"]))[: args.n]
    per_group = collections.Counter(t["group"] for t in pool)
    unreachable = sum(n for g, n in per_group.items() if g not in offer)
    print(f"{len(pool)} legitimate tickets to route ("
          + ", ".join(f"{s} {sum(t['split'] == s for t in pool)}" for s in sorted({t['split'] for t in pool}, key=str))
          + "); left out: " + (", ".join(f"{k} {v}" for k, v in sorted(dropped.items())) or "none"))
    print(f"groups file {args.groups_file.name} (sha256 {digest}): {sum(bool(d) for d in described.values())} described; "
          f"offering {len(groups)} groups ({sum(bool(offer[g]) for g in groups)} with a description); prompt "
          f"{PROMPT_VERSION}, {variant}")
    for n in notes:
        print(f"   note: {n}")
    print("   tickets per expected group: " + ", ".join(f"{g} {n}" for g, n in per_group.most_common()))
    if unreachable:
        print(f"   {unreachable} tickets expect a group that is not offered (always wrong)")
    if args.dry_run:
        return

    key = (PROMPT_VERSION, digest, variant)
    done: set[tuple[str, str]] = set()
    if args.out.exists():
        done = {(r["model"], r["ref"]) for r in map(json.loads, args.out.open())
                if (r.get("prompt_version"), r.get("groups_sha"), r.get("variant")) == key}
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
            print(f"\n== {model}: {len(todo)} to route, {len(pool) - len(todo)} done earlier")
            if not todo:
                continue
            t0 = time.monotonic()
            api.call("chat", {"model": model, "messages": [{"role": "user", "content": "ok"}], "stream": False,
                              "options": {"num_ctx": NUM_CTX, "num_predict": 1}})
            gpu = api.placement(model)
            print(f"   loaded in {time.monotonic() - t0:.0f} s; on GPU: {gpu if gpu is not None else '?'}")
            think_ok, c, lat = [True], collections.Counter(), []
            for i, t in enumerate(todo, 1):
                user = f"Groups:\n{glist}\n\n{t['text']}"
                t1 = time.monotonic()
                resp, answer = {}, None
                for limit in (args.num_predict, args.retry_predict):
                    try:
                        resp = classify(api, model, SYSTEM, user, schema, think_ok, limit, args.top_logprobs)
                        answer = json.loads(resp["message"]["content"])["group"]
                        if answer not in offer:
                            c["answer not among the groups"] += 1
                            answer = None
                        break
                    except (urllib.error.URLError, TimeoutError, KeyError, TypeError, json.JSONDecodeError):
                        answer = None
                        if resp.get("done_reason") != "length" or limit == args.retry_predict:
                            break
                        c["retried with more output tokens"] += 1
                dt = time.monotonic() - t1
                lat.append(dt)
                c["invalid"] += answer is None
                gp = group_probs(resp, groups) if answer is not None else None
                if answer is not None:
                    c["probabilities from log-probabilities" if gp else "answer only (no log-probabilities)"] += 1
                    if gp and gp["chosen"] != answer:
                        c["log-probability path disagrees with the answer"] += 1
                    c["hit num_ctx"] += (resp.get("prompt_eval_count") or 0) >= NUM_CTX - 1
                probs = sorted((gp or {}).get("probs", {}).items(), key=lambda kv: -kv[1])
                runner = next((g for g, _ in probs if g != answer), None)
                out.write(json.dumps({
                    "model": model, "prompt_version": PROMPT_VERSION, "groups_sha": digest, "variant": variant,
                    "n_groups": len(groups), "ref": t["ref"], "split": t["split"],
                    "subject_hash": t["subject_hash"], "expected_group": t["group"],
                    "expected_offered": t["group"] in offer, "pred_group": answer,
                    "p_chosen": gp["p_chosen"] if gp and gp["chosen"] == answer else None,
                    "p_mass": gp["p_mass"] if gp else None, "runner_up": runner,
                    "probs": dict(probs[:8]) if gp else None,
                    "alternatives": gp["alternatives"] if gp else None,
                    "latency_s": round(dt, 3), "done_reason": resp.get("done_reason"),
                    "eval_count": resp.get("eval_count"), "prompt_tokens": resp.get("prompt_eval_count"),
                    "gpu_share": gpu}) + "\n")
                out.flush()
                if i == 20 or i % 200 == 0:
                    per = statistics.median(lat)
                    print(f"   {i}/{len(todo)}: {per:.2f} s per ticket, ~{per * (len(todo) - i) / 60:.0f} min left")
            print(f"   done in {(time.monotonic() - t0) / 60:.1f} min; " + ", ".join(f"{k} {v}" for k, v in sorted(c.items()) if v))
    if args.restore_model:
        try:
            api.call("chat", {"model": args.restore_model, "messages": [{"role": "user", "content": "ok"}],
                              "stream": False, "options": {"num_ctx": NUM_CTX, "num_predict": 1}})
            print(f"\nreloaded {args.restore_model} (num_ctx {NUM_CTX}) for the spam filter")
        except Exception as e:  # never fail the run on this
            print(f"\ncould not reload {args.restore_model}: {type(e).__name__}")
    print(f"predictions: {args.out}\nnext: python3 group_report.py {args.out} --html report.html --csv-dir csv")


if __name__ == "__main__":
    main()
