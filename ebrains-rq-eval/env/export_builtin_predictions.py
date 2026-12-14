# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Export Zammad's own AI agent's group choices from a LOCAL test Zammad as a prediction file (RQ2 baseline).

    uv run env/export_builtin_predictions.py RELEASE --out preds-builtin.jsonl

For every ticket replayed by env/replay_as_new.py (replay-state.json next to the token), reads the
ticket field ai_builtin_group (env/setup_routing_fields.py), which Zammad's Categorizer agent fills
in, and writes one row per ticket in the format of eval/model_compare.py --predictions:
{model, ref, expected_spam, expected_destination, pred_spam, pred_destination}. Labels come from the
release, read locally; nothing is written to Zammad. A ticket whose field is still empty is written
with pred_destination null (counted as wrong by eval/routing_report.py --refs-from union, left out
with the default intersection) and counted on screen.

GET requests only, localhost only. Prints counts only. --out holds refs and labels, no text: keep it
with the data, outside git.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from load_tickets import DEFAULT_TOKEN, TestZammad  # noqa: E402

FIELD = "ai_builtin_group"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("release", type=Path, help="release folder or tickets.jsonl (labels)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--token-file", type=Path, default=DEFAULT_TOKEN)
    ap.add_argument("--name", default="zammad-builtin", help="system name in the prediction file")
    args = ap.parse_args()

    z = TestZammad(args.url, args.token_file.read_text().strip(), dry=True)  # dry: GET only
    state_file = args.token_file.parent / "replay-state.json"
    if not state_file.exists():
        sys.exit(f"no {state_file}: replay tickets with env/replay_as_new.py first")
    replayed: dict[str, int] = json.loads(state_file.read_text())
    path = args.release / "tickets.jsonl" if args.release.is_dir() else args.release
    labels = {r["ref"]: r["labels"] for r in map(json.loads, path.open()) if r["ref"] in replayed and r.get("labels")}

    c: collections.Counter = collections.Counter()
    rows = []
    for ref, tid in sorted(replayed.items()):
        lab = labels.get(ref)
        if not lab:
            c["no labels in the release"] += 1
            continue
        t = z.call("GET", f"tickets/{tid}")
        if not t:
            c["not readable"] += 1
            continue
        value = t.get(FIELD) or None
        c["filled" if value else "empty"] += 1
        rows.append({"model": args.name, "ref": ref, "expected_spam": bool(lab.get("spam")),
                     "expected_destination": lab.get("destination"),
                     "pred_spam": value == "Spam", "pred_destination": None if value == "Spam" else value})
    args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(replayed)} replayed tickets: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    print("HTTP calls: " + ", ".join(f"{k} ×{v}" for k, v in sorted(z.status.items())))
    print(f"predictions: {args.out}")


if __name__ == "__main__":
    main()
