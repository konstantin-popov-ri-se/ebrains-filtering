# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""RQ1: write the tickets file with the reviewed spam labels applied, and a manifest tying it together.

    python3 label_update_tickets.py tickets.jsonl --decisions review.decisions.jsonl --out tickets-new.jsonl

Reads the tickets file and the decisions log; asks nothing and shows no ticket text.

The output has the same tickets in the same order and the same structure as the input: for each
ticket whose latest decision gives another label, labels.spam is set to it; nothing else changes,
and no review annotation is added. Lines not changed are copied byte for byte; changed lines are
written in the input's JSON style where it can be recognised. Decided labels equal to the input's
leave the line as it is.

Checks: the tickets file must have the SHA-256 the log was bound to (else it stops, unless
--allow-changed-input); problems the checksum can't catch (a decided ticket missing from the file,
its label differing from the original the log recorded, refs occurring twice) are reported, and such
decisions are not applied. The input is never overwritten.

The manifest (--out + .manifest.json) records the input, decisions log and output files with their
sizes and SHA-256, the time, the counts, and each changed ticket (ref, from, to): what a later
update of the live system would apply. A new review of the output file finds this manifest and
records it as its lineage.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from review_common import DecisionLog, consistency, fingerprint, now, read_tickets, ticket_label  # noqa: E402

STYLES = [{"ensure_ascii": False}, {"ensure_ascii": True},
          {"ensure_ascii": False, "separators": (",", ":")}, {"ensure_ascii": True, "separators": (",", ":")}]


def dump_like(obj: dict, original: str) -> tuple[str, bool]:
    """obj in the JSON style of the original line; (text, style recognised)."""
    src = original.rstrip("\n")
    parsed = json.loads(src)
    for kw in STYLES:
        if json.dumps(parsed, **kw) == src:
            return json.dumps(obj, **kw), True
    return json.dumps(obj, ensure_ascii=False), False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tickets", type=Path, help="the tickets.jsonl snapshot the log was made for")
    ap.add_argument("--decisions", type=Path, required=True, help="the decisions log")
    ap.add_argument("--out", type=Path, required=True, help="the new tickets file (not the input)")
    ap.add_argument("--allow-changed-input", action="store_true",
                    help="continue although the tickets file differs from the one the log was made for")
    args = ap.parse_args()

    if args.out.resolve() == args.tickets.resolve():
        sys.exit("--out must differ from the input: the input is never overwritten")
    if not args.decisions.exists():
        sys.exit(f"{args.decisions}: no decisions log")
    log = DecisionLog(args.decisions)
    fp_in = log.bind(args.tickets, create=False, allow_change=args.allow_changed_input)
    fp_log = fingerprint(args.decisions)
    state = log.state()
    tickets, dups = read_tickets(args.tickets, set(state))
    problems = consistency(tickets, dups, [], state, log)
    skip = {ref for ref, d in state.items() if ref not in tickets or ticket_label(tickets[ref]) != d["original"]}
    skip |= set(dups) & set(state)

    tmp = args.out.with_name(args.out.name + ".tmp")
    changes, kept, styled_off, applied = [], 0, 0, set()
    with args.tickets.open() as fin, tmp.open("w") as fout:
        for line in fin:
            if not line.strip():
                fout.write(line)
                continue
            rec = json.loads(line)
            ref = rec.get("ref")
            d = state.get(ref)
            if d is None or ref in skip or ref in applied:
                fout.write(line if line.endswith("\n") else line + "\n")
                continue
            applied.add(ref)
            new = d["label"] == "spam"
            if bool(rec["labels"]["spam"]) == new:
                kept += 1
                fout.write(line if line.endswith("\n") else line + "\n")
                continue
            rec["labels"]["spam"] = new
            text, ok = dump_like(rec, line)
            styled_off += not ok
            fout.write(text + "\n")
            changes.append({"ref": ref, "from": d["original"], "to": d["label"], "decided_at": d["at"],
                            "reviewer": d.get("reviewer")})
    os.replace(tmp, args.out)
    fp_out = fingerprint(args.out, count=True)
    manifest = {"created_at": now(), "tool": "label_update_tickets.py",
                "input": fp_in, "decisions": {**fp_log, "records": len(log.records)}, "output": fp_out,
                "counts": {"tickets": fp_out.get("count"), "decided": len(state), "changed": len(changes),
                           "confirmed": kept, "not_applied": len(skip)},
                "changes": changes, "not_applied": sorted(skip), "problems": problems}
    man = args.out.with_name(args.out.name + ".manifest.json")
    man.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    for p in problems:
        print(f"INCONSISTENT: {p}")
    print(f"wrote {args.out}: {fp_out.get('count')} tickets, {len(changes)} spam labels changed "
          f"({sum(c['to'] == 'legitimate' for c in changes)} spam -> legitimate, "
          f"{sum(c['to'] == 'spam' for c in changes)} legitimate -> spam), {kept} confirmed unchanged")
    if skip:
        print(f"NOT APPLIED: {len(skip)} decisions (see the problems above): {', '.join(sorted(skip)[:10])}")
    if styled_off:
        print(f"NOTE: {styled_off} changed lines written in the default JSON style (the input's was not recognised)")
    print(f"manifest: {man}\n   input  sha256 {fp_in['sha256']}\n   output sha256 {fp_out['sha256']}")


if __name__ == "__main__":
    main()
