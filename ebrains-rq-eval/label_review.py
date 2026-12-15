# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""RQ1: review the labels label_check.py flagged, one list at a time. Writes only the decisions log.

    python3 label_review.py tickets.jsonl --suspects label-check --list spam --decisions review.decisions.jsonl

Run it on the data machine only: it shows ticket text in the terminal. It sends nothing anywhere
and never changes the tickets file.

--list spam: tickets labelled spam that the models think legitimate; --list legit: the reverse.
Goes over the undecided ones, most suspicious first, down to --min-p. Each screen shows the original
label and the current state, what the models saw (subject and first customer message, cleaned as in
spam_models.py), the context they did not see, and the label check's numbers. Keys:

    s      label spam               l   label legitimate          (decided)
    Enter  next ticket, nothing recorded
    a      annotate: a note on this ticket, saved at once
    u      undo this ticket's decision: back to undecided
    b      back to the previous ticket      f   full text in a pager
    q      quit (Ctrl-C and Ctrl-D too)

The decisions log is append-only (see review_common.py): every decision, undo and note is added at
once with its time. The first run binds the log to the tickets file by its SHA-256; later runs check
it and stop if the file differs (--allow-changed-input continues and records it). A rerun continues
with the tickets still undecided. To go over decisions again use label_revise.py; to make the new
tickets file, label_update_tickets.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from review_common import (DecisionLog, LABEL_OF_LIST, consistency, load_suspects, make_units,  # noqa: E402
                           read_tickets, review_loop, start_session, summary)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tickets", type=Path, help="the tickets.jsonl snapshot the label check was made on")
    ap.add_argument("--suspects", type=Path, required=True, help="label_check.py --out-dir folder")
    ap.add_argument("--list", choices=["spam", "legit"], required=True,
                    help="spam: labelled spam, probably legitimate; legit: labelled legitimate, probably spam")
    ap.add_argument("--decisions", type=Path, required=True, help="the decisions log (created if missing)")
    ap.add_argument("--min-p", type=float, default=0.5, help="review down to this P(label wrong) (default %(default)s)")
    ap.add_argument("--refs", help="comma-separated tickets: only these (any P)")
    ap.add_argument("--reviewer", help="name recorded with each decision")
    ap.add_argument("--max-chars", type=int, default=6000, help="message length the models saw (default %(default)s)")
    ap.add_argument("--lines", type=int, default=45, help="lines per screen before f is needed (default %(default)s)")
    ap.add_argument("--allow-changed-input", action="store_true",
                    help="continue although the tickets file differs from the one the log was made for")
    args = ap.parse_args()

    log = DecisionLog(args.decisions)
    log.bind(args.tickets, create=True, allow_change=args.allow_changed_input)
    refs = {r.strip() for r in args.refs.split(",") if r.strip()} if args.refs else None
    suspects = load_suspects(args.suspects, args.list, -1.0 if refs else args.min_p)
    if refs is not None:
        suspects = [s for s in suspects if s["ref"] in refs]
    tickets, dups = read_tickets(args.tickets, {s["ref"] for s in suspects} | set(log.state()))
    state = log.state()
    for problem in consistency(tickets, dups, suspects, state, log):
        print(f"INCONSISTENT: {problem}")
    todo = [s for s in suspects if s["ref"] not in state]
    print(f"{len(suspects)} tickets labelled {LABEL_OF_LIST[args.list]} flagged"
          f"{'' if refs else f' with P(label wrong) >= {args.min_p}'}; {len(suspects) - len(todo)} decided earlier, "
          f"{len(todo)} to review. Log: {args.decisions}")
    if todo:
        session = start_session(log, "review", args.list, args.reviewer, args.suspects)
        review_loop(make_units(todo), tickets, log, session, "review", args.reviewer, args.max_chars, args.lines)
    print(f"\n{summary(log)}\nNext: label_revise.py to go over decisions, label_update_tickets.py to write the new tickets file.")


if __name__ == "__main__":
    main()
