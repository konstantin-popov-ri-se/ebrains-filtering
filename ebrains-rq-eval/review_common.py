"""Shared code of the label review tools: label_review.py, label_revise.py, label_update_tickets.py.

The decisions file is an append-only log in JSON lines. Nothing in it is ever changed or removed;
every run adds records with UTC timestamps, so resumed and revised reviews show in the times.

    {"type": "header", "format": 1, "created_at", "tickets": {"path", "size", "sha256", "count"},
     "lineage": the manifest that produced the tickets file, if there is one beside it}
    {"type": "session", "at", "tool": "review" | "revise", "list", "reviewer", "suspects": {...}}
    {"type": "decision", "at", "session", "tool", "ref", "original": "spam" | "legitimate",
     "label": "spam" | "legitimate" | null (undo: back to undecided), "p", "reviewer", "unit"}
    {"type": "note", "at", "session", "tool", "ref", "text", "reviewer"}
    {"type": "rebind", "at", "tickets": {...}, "reason"}    (only with --allow-changed-input)

A ticket's state is its latest decision record: no record, or label null, means undecided.

Grouping, later: the review loop works on units. A unit is a list of tickets decided together;
make_units() gives one ticket per unit now. A grouping rule would return larger units; decisions
are still recorded one per ticket, with "unit" naming the unit, so the log format, the revise tool
and the update tool stay as they are.
"""

from __future__ import annotations

import csv
import hashlib
import json
import pydoc
import shutil
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spam_models import clean, first_customer  # noqa: E402

FORMAT = 1
LISTS = {"spam": "suspect_spam_labels.csv", "legit": "suspect_legit_labels.csv"}
LABEL_OF_LIST = {"spam": "spam", "legit": "legitimate"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def label_name(spam: bool | None) -> str | None:
    return None if spam is None else ("spam" if spam else "legitimate")


# ---- files and checksums ------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(path: Path, count: bool = False) -> dict:
    out = {"path": str(path.resolve()), "size": path.stat().st_size, "sha256": sha256_file(path)}
    if count:
        with path.open() as fh:
            out["count"] = sum(1 for line in fh if line.strip())
    return out


def lineage_of(tickets: Path, sha: str) -> dict | None:
    """The manifest beside the tickets file, if it says it produced exactly this file."""
    man = tickets.with_name(tickets.name + ".manifest.json")
    if man.exists():
        try:
            m = json.loads(man.read_text())
        except json.JSONDecodeError:
            return None
        if (m.get("output") or {}).get("sha256") == sha:
            return m
    return None


# ---- the decisions log --------------------------------------------------------------------------
class DecisionLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.records = [json.loads(line) for line in path.open() if line.strip()] if path.exists() else []

    @property
    def header(self) -> dict | None:
        return next((r for r in self.records if r.get("type") == "header"), None)

    def bound_tickets(self) -> dict | None:
        """The tickets file the log is bound to: the header's, or the latest rebind's."""
        out = None
        for r in self.records:
            if r.get("type") in ("header", "rebind"):
                out = r["tickets"]
        return out

    def append(self, rec: dict) -> dict:
        with self.path.open("a") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.records.append(rec)
        return rec

    def bind(self, tickets: Path, create: bool, allow_change: bool) -> dict:
        """Check (or, for a new log, record) the tickets file's checksum. Exits on a mismatch unless allowed."""
        fp = fingerprint(tickets, count=True)
        bound = self.bound_tickets()
        if bound is None:
            if not create:
                sys.exit(f"{self.path}: no decisions log here (start one with label_review.py)")
            self.append({"type": "header", "format": FORMAT, "created_at": now(), "tickets": fp,
                         "lineage": lineage_of(tickets, fp["sha256"])})
            return fp
        if bound["sha256"] != fp["sha256"]:
            msg = (f"{tickets} is not the tickets file this log was made for:\n"
                   f"   log:  sha256 {bound['sha256']}  size {bound['size']}  {bound['path']}\n"
                   f"   file: sha256 {fp['sha256']}  size {fp['size']}  {fp['path']}")
            if not allow_change:
                sys.exit(msg + "\nGive the original file, or --allow-changed-input after checking what changed.")
            print("WARNING: " + msg + "\nContinuing (--allow-changed-input); recorded in the log.")
            self.append({"type": "rebind", "at": now(), "tickets": fp, "reason": "--allow-changed-input"})
        return fp

    def state(self) -> dict[str, dict]:
        """ref -> latest decision record with a label (undecided tickets are absent)."""
        out: dict[str, dict] = {}
        for r in self.records:
            if r.get("type") == "decision":
                if r.get("label") is None:
                    out.pop(r["ref"], None)
                else:
                    out[r["ref"]] = r
        return out

    def notes(self) -> dict[str, list[dict]]:
        out: dict[str, list[dict]] = {}
        for r in self.records:
            if r.get("type") == "note":
                out.setdefault(r["ref"], []).append(r)
        return out


# ---- tickets and suspects -----------------------------------------------------------------------
def read_tickets(path: Path, refs: set[str] | None = None) -> tuple[dict[str, dict], list[str]]:
    """ref -> record (first occurrence), and the refs that occur more than once."""
    out: dict[str, dict] = {}
    seen: dict[str, int] = {}
    with path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            ref = rec.get("ref")
            seen[ref] = seen.get(ref, 0) + 1
            if (refs is None or ref in refs) and ref not in out:
                out[ref] = rec
    return out, sorted(r for r, n in seen.items() if n > 1)


def ticket_label(rec: dict | None) -> str | None:
    labels = (rec or {}).get("labels") or {}
    return label_name(None if labels.get("spam") is None else bool(labels["spam"]))


def load_suspects(folder: Path | None, which: str, min_p: float = -1.0) -> list[dict]:
    """Rows of label_check.py's list (spam or legit), most suspicious first."""
    if folder is None:
        return []
    path = folder / LISTS[which]
    if not path.exists():
        sys.exit(f"missing {path}: run label_check.py with --out-dir {folder}")
    rows = []
    for r in csv.DictReader(path.open()):
        p = float(r["p_label_wrong"])
        if p >= min_p:
            models = {k[len("p_spam "):]: float(v) for k, v in r.items() if k.startswith("p_spam ") and v}
            rows.append({"ref": r["ref"], "split": r["split"], "label": r["label"], "p": p,
                         "n_models": int(r["n_models"]), "n_disagree": int(r["n_disagree"]), "models": models})
    return sorted(rows, key=lambda r: (-r["p"], r["ref"]))


def make_units(items: list[dict]) -> list[list[dict]]:
    """One ticket per unit. The place to add a grouping rule later."""
    return [[it] for it in items]


def consistency(tickets: dict[str, dict], duplicates: list[str], suspects: list[dict], state: dict[str, dict],
                log: DecisionLog) -> list[str]:
    """Problems that checksums can't catch. Reported, never fatal."""
    out = []
    if duplicates:
        out.append(f"{len(duplicates)} refs occur more than once in the tickets file "
                   f"(the first occurrence is used): {', '.join(duplicates[:5])}{' ...' if len(duplicates) > 5 else ''}")
    miss = [s["ref"] for s in suspects if s["ref"] not in tickets]
    if miss:
        out.append(f"{len(miss)} flagged tickets are not in the tickets file: {', '.join(miss[:5])}")
    diff = [s["ref"] for s in suspects if s["ref"] in tickets and ticket_label(tickets[s["ref"]]) != s["label"]]
    if diff:
        out.append(f"{len(diff)} flagged tickets have another label in the tickets file than in the label check "
                   f"(predictions made on other data?): {', '.join(diff[:5])}")
    for ref, d in state.items():
        if ref not in tickets:
            out.append(f"decided ticket {ref} is not in the tickets file")
        elif ticket_label(tickets[ref]) != d["original"]:
            out.append(f"decided ticket {ref}: the log says its original label was {d['original']}, "
                       f"the tickets file says {ticket_label(tickets[ref])}")
    bad = [r for r in log.records if r.get("type") not in ("header", "session", "decision", "note", "rebind")]
    if bad:
        out.append(f"{len(bad)} records of unknown type in the decisions log")
    return out


# ---- display ------------------------------------------------------------------------------------
def wrap(text: str, width: int) -> list[str]:
    lines = []
    for para in text.splitlines():
        lines.extend(textwrap.wrap(para, width) or [""])
    return lines


def describe(d: dict | None) -> str:
    if not d:
        return "undecided"
    how = "kept" if d["label"] == d["original"] else "changed"
    return f"{d['label']} ({how}, decided {d['at']} in {d.get('tool') or 'review'})"


def render(it: dict, rec: dict | None, pos: int, n: int, current: dict | None, notes: list[dict],
           max_chars: int, width: int) -> str:
    bar = "=" * width
    orig = (it.get("label") or ticket_label(rec) or "?").upper()
    p = f"P(label wrong) {it['p']:.3f}   {it['n_disagree']} of {it['n_models']} models disagree" if it.get("n_models") else ""
    head = [bar, f"[{pos}/{n}]  {it['ref']}  ({it.get('split') or (rec or {}).get('split')})   {p}",
            f"original label: {orig}     now: {describe(current)}", bar]
    if rec is None:
        return "\n".join(head + ["(ticket not found in the tickets file)"])
    inp, labels = rec.get("input") or {}, rec.get("labels") or {}
    m = first_customer(rec) or {}
    seen = [f"Subject: {inp.get('subject') or ''}", "", "Message:", *wrap(clean(m.get("body_text"), max_chars), width)]
    contact = inp.get("contact") or {}
    ctx = [f"channel {inp.get('channel')}, created {inp.get('created_at')}, first message sent {m.get('sent_at')}",
           f"from: {m.get('author') or contact.get('name')}  organisation: {contact.get('organization')}  "
           f"prior tickets: {contact.get('prior_ticket_count')}",
           f"final group: {labels.get('final_group')}  state: {labels.get('final_state')}  "
           f"tags: {', '.join(labels.get('tags') or []) or '-'}",
           f"final title: {labels.get('final_title')}",
           f"messages in ticket: {len(inp.get('messages') or [])}  attachments in first: {len(m.get('attachments') or [])}"]
    h = m.get("email_headers") or {}
    for k in h:
        if k.lower() in ("from", "reply-to", "return-path", "list-unsubscribe", "precedence", "x-spam-score",
                         "x-spam-status", "authentication-results", "received-spf"):
            ctx.append(f"{k}: {str(h[k])[:max(20, width - len(k) - 2)]}")
    tail = []
    if it.get("models"):
        tail.append("calibrated P(spam) per model: " + "  ".join(f"{mm} {pp:.2f}" for mm, pp in it["models"].items()))
    for nt in notes:
        tail.append(f"note ({nt['at']}): {nt['text']}")
    return "\n".join(head + ["-- what the models saw " + "-" * max(0, width - 23)] + seen
                     + ["-- context the models did not see " + "-" * max(0, width - 34)] + ctx + tail)


def fit(full: str, max_lines: int) -> str:
    lines = full.splitlines()
    if len(lines) <= max_lines:
        return full
    cut = next((i for i, l in enumerate(lines) if l.startswith("-- context the models")), len(lines))
    room = max(6, max_lines - (len(lines) - cut) - 1)
    return "\n".join(lines[:room] + [f"   ... {cut - room} more lines: f for the full text ..."] + lines[cut:])


def ask(prompt: str) -> str:
    try:
        return input(prompt).strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return "q"


KEYS = ("[s]pam  [l]egitimate  [Enter] next  [a]nnotate  [u]ndo decision  [b]ack  [f]ull text  [q]uit")


def review_loop(units: list[list[dict]], tickets: dict[str, dict], log: DecisionLog, session: str, tool: str,
                reviewer: str | None, max_chars: int = 6000, max_lines: int = 45) -> None:
    """Go over the units. s / l decide, Enter moves on, a annotates, u undoes, b goes back, q stops.
    Every decision and note is appended to the log at once."""
    width = min(100, shutil.get_terminal_size((100, 40)).columns)
    pos = 0
    while True:
        if pos >= len(units):
            if not units or ask("\nend of the list: [b]ack, or [q]uit? ") != "b":
                return
            pos = len(units) - 1
            continue
        unit = units[pos]
        it = unit[0]
        rec = tickets.get(it["ref"])
        state = log.state()
        full = render(it, rec, pos + 1, len(units), state.get(it["ref"]), log.notes().get(it["ref"], []),
                      max_chars, width)
        print("\n" + fit(full, max_lines))
        a = ask(f"{KEYS}\n> ")
        if a in ("s", "l"):
            label = "spam" if a == "s" else "legitimate"
            for u in unit:
                log.append({"type": "decision", "at": now(), "session": session, "tool": tool, "ref": u["ref"],
                            "original": u.get("label") or ticket_label(tickets.get(u["ref"])), "label": label,
                            "p": u.get("p"), "reviewer": reviewer, "unit": [x["ref"] for x in unit] if len(unit) > 1 else None})
            print(f"   {label}")
            pos += 1
        elif a == "":
            pos += 1
        elif a == "a":
            try:
                text = input("annotation: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                text = ""
            if text:
                for u in unit:
                    log.append({"type": "note", "at": now(), "session": session, "tool": tool, "ref": u["ref"],
                                "text": text, "reviewer": reviewer})
                print("   noted")
        elif a == "u":
            if not any(u["ref"] in state for u in unit):
                print("   undecided already")
                continue
            for u in unit:
                if u["ref"] in state:
                    log.append({"type": "decision", "at": now(), "session": session, "tool": tool, "ref": u["ref"],
                                "original": state[u["ref"]]["original"], "label": None, "p": u.get("p"),
                                "reviewer": reviewer, "unit": None})
            print("   undone: undecided")
        elif a == "b":
            if pos == 0:
                print("   this is the first ticket")
            else:
                pos -= 1
        elif a == "f":
            pydoc.pager(full)
        elif a == "q":
            return
        else:
            print("   ?  " + KEYS)


def start_session(log: DecisionLog, tool: str, which: str | None, reviewer: str | None, suspects: Path | None) -> str:
    at = now()
    sus = None
    if suspects is not None and which is not None and (suspects / LISTS[which]).exists():
        sus = fingerprint(suspects / LISTS[which])
    log.append({"type": "session", "at": at, "tool": tool, "list": which, "reviewer": reviewer, "suspects": sus})
    return at


def summary(log: DecisionLog) -> str:
    st = log.state()
    changed = sum(d["label"] != d["original"] for d in st.values())
    return (f"{len(st)} tickets decided ({changed} changed, {len(st) - changed} kept); "
            f"{sum(r.get('type') == 'decision' for r in log.records)} decision records, "
            f"{sum(r.get('type') == 'session' for r in log.records)} sessions")
