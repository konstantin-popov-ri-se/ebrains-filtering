# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""RQ1: go over label decisions already made, or print the decisions log.

    python3 label_revise.py tickets.jsonl --decisions review.decisions.jsonl --history
    python3 label_revise.py tickets.jsonl --decisions review.decisions.jsonl --list spam --only changed --suspects label-check

Run it on the data machine only: it shows ticket text in the terminal. It never changes the tickets
file; like label_review.py it only appends to the decisions log.

--history prints the log (sessions, decisions, undos, notes, with their times; refs only, no ticket
text), a consistency check and a summary, and stops.

Otherwise it goes over the decided tickets whose original label is --list (spam or legit), --only
changed, kept or all of them, or --refs; most suspicious first when --suspects gives the label
check's numbers. Same keys as label_review.py: s / l decide again (a new record), u undoes the
decision (the ticket is undecided again and label_review.py will offer it), Enter leaves it as it
is, a annotates, b goes back, f shows the full text, q quits.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from review_common import (DecisionLog, LABEL_OF_LIST, consistency, load_suspects, make_units,  # noqa: E402
                           read_tickets, review_loop, start_session, summary)


def print_history(log: DecisionLog) -> None:
    print(f"{'time (UTC)':<26} {'record':<9} {'ticket':<20} {'label':<26} {'tool':<7} {'by':<10} note")
    for r in log.records:
        t = r.get("type")
        if t == "header":
            tk = r["tickets"]
            print(f"{r['created_at']:<26} {'header':<9} {'':<20} tickets sha256 {tk['sha256'][:16]}... "
                  f"{tk.get('count')} tickets, {tk['path']}")
        elif t == "rebind":
            print(f"{r['at']:<26} {'rebind':<9} {'':<20} tickets sha256 {r['tickets']['sha256'][:16]}... ({r.get('reason')})")
        elif t == "session":
            print(f"{r['at']:<26} {'session':<9} {'':<20} {r['tool'] + (' list ' + r['list'] if r.get('list') else ''):<26} "
                  f"{'':<7} {r.get('reviewer') or '':<10}")
        elif t == "decision":
            lab = (f"{r['original']} -> {r['label']}" if r.get("label") else f"undo ({r['original']})")
            print(f"{r['at']:<26} {'decision':<9} {r['ref']:<20} {lab:<26} {r.get('tool') or '':<7} "
                  f"{r.get('reviewer') or '':<10}")
        elif t == "note":
            print(f"{r['at']:<26} {'note':<9} {r['ref']:<20} {'':<26} {r.get('tool') or '':<7} "
                  f"{r.get('reviewer') or '':<10} {r['text']}")
        else:
            print(f"{'?':<26} {str(t):<9} unknown record")
    revised = {}
    for r in log.records:
        if r.get("type") == "decision":
            revised[r["ref"]] = revised.get(r["ref"], 0) + 1
    print(f"\n{summary(log)}; {sum(n > 1 for n in revised.values())} tickets decided more than once")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tickets", type=Path, help="the tickets.jsonl snapshot the log was made for")
    ap.add_argument("--decisions", type=Path, required=True, help="the decisions log")
    ap.add_argument("--history", action="store_true", help="print the log and stop")
    ap.add_argument("--list", choices=["spam", "legit"], help="decided tickets originally labelled spam or legit")
    ap.add_argument("--only", choices=["all", "changed", "kept"], default="all", help="which decisions (default all)")
    ap.add_argument("--refs", help="comma-separated tickets: only these")
    ap.add_argument("--suspects", type=Path, help="label_check.py --out-dir folder, for its numbers and order")
    ap.add_argument("--reviewer", help="name recorded with each decision")
    ap.add_argument("--max-chars", type=int, default=6000)
    ap.add_argument("--lines", type=int, default=45)
    ap.add_argument("--allow-changed-input", action="store_true",
                    help="continue although the tickets file differs from the one the log was made for")
    args = ap.parse_args()

    if not args.decisions.exists():
        sys.exit(f"{args.decisions}: no decisions log (start one with label_review.py)")
    log = DecisionLog(args.decisions)
    log.bind(args.tickets, create=False, allow_change=args.allow_changed_input)
    state = log.state()
    if args.history:
        tickets, dups = read_tickets(args.tickets, set(state))
        print_history(log)
        for problem in consistency(tickets, dups, [], state, log):
            print(f"INCONSISTENT: {problem}")
        return
    if not args.list and not args.refs:
        sys.exit("give --list spam or --list legit (or --refs)")

    numbers = {}
    for which in ("spam", "legit"):
        if args.suspects is not None and (args.suspects / f"suspect_{which}_labels.csv").exists():
            numbers.update({s["ref"]: s for s in load_suspects(args.suspects, which)})
    refs = {r.strip() for r in args.refs.split(",") if r.strip()} if args.refs else None
    items = []
    for ref, d in state.items():
        if args.list and d["original"] != LABEL_OF_LIST[args.list]:
            continue
        if args.only == "changed" and d["label"] == d["original"] or args.only == "kept" and d["label"] != d["original"]:
            continue
        if refs is not None and ref not in refs:
            continue
        items.append(numbers.get(ref) or {"ref": ref, "split": None, "label": d["original"], "p": d.get("p") or 0.0})
    items.sort(key=lambda s: (-(s.get("p") or 0.0), s["ref"]))
    tickets, dups = read_tickets(args.tickets, set(state))
    for problem in consistency(tickets, dups, [], state, log):
        print(f"INCONSISTENT: {problem}")
    print(f"{len(items)} decided tickets to revise"
          f"{' (originally ' + LABEL_OF_LIST[args.list] + ')' if args.list else ''}, {args.only}. Log: {args.decisions}")
    if items:
        session = start_session(log, "revise", args.list, args.reviewer, args.suspects)
        review_loop(make_units(items), tickets, log, session, "revise", args.reviewer, args.max_chars, args.lines)
    print(f"\n{summary(log)}")


if __name__ == "__main__":
    main()
