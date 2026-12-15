# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Test the label review tools on fictitious tickets with scripted keys (no real data).

    python3 test_label_review.py

label_review.py: one list at a time, s / l / Enter / a / u / b / q, resuming, the log binding to the
tickets file by SHA-256. label_revise.py: --only changed, undo, --history. label_update_tickets.py:
only labels.spam changes, unchanged lines byte for byte, changed lines in the input's JSON style, no
annotations, the manifest, refusing a different tickets file, reporting (not applying) decisions that
no longer fit, never overwriting the input, and lineage when the output is reviewed again.
"""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def ticket(ref: str, spam: bool, subject: str, body: str) -> dict:
    return {"schema_version": 1, "ref": ref, "split": "test",
            "input": {"subject": subject, "channel": "email", "created_at": "2026-08-01T10:00:00+02:00",
                      "contact": {"name": "person-x", "organization": "Example Universität", "prior_ticket_count": 0},
                      "messages": [{"author_role": "customer", "author": "person-x", "sent_at": "2026-08-01T10:00:01+02:00",
                                    "body_text": body + "\n> quoted line\n", "attachments": []}]},
            "labels": {"spam": spam, "final_group": "Spam" if spam else "Routing", "label_final": True, "tags": []}}


def write_csv(path: Path, rows: list[tuple[str, str, float]]) -> None:
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rank", "ref", "split", "label", "p_label_wrong", "combined_log_odds", "n_models", "n_disagree",
                    "p_spam a:1b"])
        for i, (ref, label, p) in enumerate(rows, 1):
            w.writerow([i, ref, "test", label, p, 0.0, 1, 1, 0.1])


def run(tool: str, args: list, answers: str = "", ok: bool = True) -> subprocess.CompletedProcess:
    out = subprocess.run([sys.executable, "-I", str(HERE / tool), *map(str, args)], input=answers,
                         capture_output=True, text=True, timeout=60)
    assert (out.returncode == 0) == ok, (tool, out.returncode, out.stdout[-2000:], out.stderr[-2000:])
    return out


def records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        tks = [ticket("zammad:1", True, "Conference announcement", "Dear colleagues, the workshop ..."),
               ticket("zammad:2", True, "Conference announcement", "Another text"),
               ticket("zammad:3", True, "Offer", "Buy"),
               ticket("zammad:4", False, "Cheap watches", "Buy now"),
               ticket("zammad:5", False, "Login problem", "I cannot log in"),
               ticket("zammad:6", True, "Unrelated", "not flagged")]
        src = t / "tickets.jsonl"
        src.write_text("".join(json.dumps(x) + "\n" for x in tks))  # default style: ", " and ensure_ascii
        original = src.read_bytes()
        (t / "lc").mkdir()
        write_csv(t / "lc" / "suspect_spam_labels.csv",
                  [("zammad:1", "spam", 0.95), ("zammad:2", "spam", 0.93), ("zammad:3", "spam", 0.20)])
        write_csv(t / "lc" / "suspect_legit_labels.csv",
                  [("zammad:4", "legitimate", 0.97), ("zammad:5", "legitimate", 0.40)])
        dec = t / "review.decisions.jsonl"
        rv = [src, "--suspects", t / "lc", "--decisions", dec, "--reviewer", "tester"]

        # review, spam list: zammad:1 annotated + legitimate, zammad:2 passed with Enter, quit at the end prompt
        r = run("label_review.py", [*rv, "--list", "spam"], "a\nnot sure, ask\nl\n\nq\n")
        assert "2 tickets labelled spam flagged with P(label wrong) >= 0.5" in r.stdout, r.stdout  # zammad:3 below
        assert "original label: SPAM     now: undecided" in r.stdout
        assert "Dear colleagues" in r.stdout and "quoted line" not in r.stdout
        recs = records(dec)
        assert recs[0]["type"] == "header" and recs[0]["tickets"]["sha256"] == hashlib.sha256(original).hexdigest()
        assert recs[0]["tickets"]["count"] == 6 and recs[1]["type"] == "session" and recs[1]["list"] == "spam"
        assert [(x["type"], x.get("ref"), x.get("label") or x.get("text")) for x in recs[2:]] == [
            ("note", "zammad:1", "not sure, ask"), ("decision", "zammad:1", "legitimate")], recs[2:]
        assert all(x.get("at") for x in recs[1:]), "every record has its time"

        # resume: only zammad:2 is left; s, then b back to it, then l; Ctrl-D ends
        r = run("label_review.py", [*rv, "--list", "spam"], "s\nb\nl\n")
        assert "1 decided earlier, 1 to review" in r.stdout, r.stdout
        assert "now: spam (kept" in r.stdout, "after b the screen shows the decision just made"
        # legit list: u on an undecided ticket does nothing; s decides
        r = run("label_review.py", [*rv, "--list", "legit"], "u\ns\n")
        assert "undecided already" in r.stdout
        assert src.read_bytes() == original, "the review never touches the tickets file"

        # revise: the changed decisions of the spam list; undo zammad:1, leave zammad:2 with Enter
        r = run("label_revise.py", [src, "--decisions", dec, "--list", "spam", "--only", "changed",
                                    "--suspects", t / "lc"], "u\n\n\nq\n")
        assert "2 decided tickets to revise (originally spam), changed" in r.stdout, r.stdout
        assert "undone: undecided" in r.stdout and "note (" in r.stdout, "the note shows with the ticket"
        st = {}
        for x in records(dec):
            if x["type"] == "decision":
                st[x["ref"]] = x["label"]
        assert st == {"zammad:1": None, "zammad:2": "legitimate", "zammad:4": "spam"}, st
        # an undone ticket is offered again by label_review.py
        r = run("label_review.py", [*rv, "--list", "spam"], "q\n")
        assert "1 decided earlier, 1 to review" in r.stdout and "zammad:1" in r.stdout

        # history: refs and times only, all record kinds, sessions counted
        h = run("label_revise.py", [src, "--decisions", dec, "--history"])
        for word in ("header", "session", "decision", "note", "undo (spam)", "spam -> legitimate", "tickets decided more than once"):
            assert word in h.stdout, (word, h.stdout)
        assert "Dear colleagues" not in h.stdout and "INCONSISTENT" not in h.stdout

        # update: zammad:2 spam -> legitimate, zammad:4 legitimate -> spam; zammad:1 undone stays spam
        new = t / "tickets-new.jsonl"
        run("label_update_tickets.py", [src, "--decisions", dec, "--out", src], ok=False)  # never the input
        r = run("label_update_tickets.py", [src, "--decisions", dec, "--out", new])
        assert "2 spam labels changed (1 spam -> legitimate, 1 legitimate -> spam)" in r.stdout, r.stdout
        a, b = original.decode().splitlines(keepends=True), new.read_text().splitlines(keepends=True)
        assert len(a) == len(b) == 6
        for i, ref in enumerate(f"zammad:{k}" for k in range(1, 7)):
            if ref in ("zammad:2", "zammad:4"):
                want = json.loads(a[i])
                want["labels"]["spam"] = not want["labels"]["spam"]
                assert b[i] == json.dumps(want) + "\n", "changed line: only labels.spam, in the input's style"
                assert "spam_review" not in b[i] and "note" not in b[i]
            else:
                assert b[i] == a[i], f"unchanged line copied byte for byte: {ref}"
        man = json.loads((t / "tickets-new.jsonl.manifest.json").read_text())
        assert man["input"]["sha256"] == hashlib.sha256(original).hexdigest()
        assert man["output"]["sha256"] == hashlib.sha256(new.read_bytes()).hexdigest()
        assert man["decisions"]["sha256"] == hashlib.sha256(dec.read_bytes()).hexdigest()
        assert {(c["ref"], c["from"], c["to"]) for c in man["changes"]} == {
            ("zammad:2", "spam", "legitimate"), ("zammad:4", "legitimate", "spam")}
        assert man["counts"]["changed"] == 2 and not man["problems"]

        # the new file is not the one the log was made for: every tool refuses it
        for tool, extra in (("label_review.py", ["--suspects", t / "lc", "--list", "spam"]), ("label_revise.py", ["--history"]),
                            ("label_update_tickets.py", ["--out", t / "x.jsonl"])):
            r = run(tool, [new, "--decisions", dec, *extra], "q\n", ok=False)
            assert "is not the tickets file this log was made for" in r.stderr + r.stdout, (tool, r.stderr)

        # a changed snapshot, accepted on purpose: the rebind is logged, a decision that no longer fits is reported
        changed = t / "tickets-changed.jsonl"
        tk4 = json.loads(a[3])
        tk4["labels"]["spam"] = True  # zammad:4 was legitimate when decided
        changed.write_text("".join(a[:3]) + json.dumps(tk4) + "\n" + "".join(a[4:]))
        r = run("label_update_tickets.py", [changed, "--decisions", dec, "--out", t / "y.jsonl", "--allow-changed-input"])
        assert "WARNING" in r.stdout and "INCONSISTENT: decided ticket zammad:4" in r.stdout, r.stdout
        assert "NOT APPLIED: 1 decisions" in r.stdout and records(dec)[-1]["type"] == "rebind"

        # reviewing the new file starts a new log that records where the file came from
        dec2 = t / "round2.decisions.jsonl"
        run("label_review.py", [new, "--suspects", t / "lc", "--list", "spam", "--decisions", dec2], "q\n")
        lin = records(dec2)[0]["lineage"]
        assert lin and lin["output"]["sha256"] == hashlib.sha256(new.read_bytes()).hexdigest()
        print(h.stdout)
    print("all ok")


if __name__ == "__main__":
    main()
