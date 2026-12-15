# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""RQ1: carry reviewed spam labels into a predictions file, so spam_report.py can be rerun on them.

    python3 preds_relabel.py tickets.jsonl tickets-reviewed.jsonl preds2.jsonl --out preds2-reviewed.jsonl

Compares the original and the reviewed tickets files (labels.spam per ref), then writes a copy of
the predictions file in which expected_spam follows the reviewed label. No model is rerun; nothing
else in the rows changes. Lines not changed are copied byte for byte. Prints counts and refs only.

Checks, all reported:
- the manifest beside the reviewed file (written by label_update_tickets.py) must name the original
  file as its input and the reviewed file as its output, by SHA-256; else it stops, unless
  --allow-mismatch. Without a manifest it warns and goes on with the computed difference;
- the label differences must match the manifest's list of changes;
- refs only in one of the files, and tickets differing in more than labels.spam;
- prediction rows whose expected_spam is neither the original nor the reviewed label (predictions
  made on other data): left as they are;
- rows already carrying the reviewed label (e.g. a file relabelled before): counted, left as they are;
- changed tickets with no prediction rows.

A manifest beside the output (--out + .manifest.json) records the four files with their SHA-256
and the changes applied. The input predictions file is never overwritten.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_update_tickets import dump_like  # noqa: E402
from review_common import fingerprint, now  # noqa: E402


def labels_and_bodies(path: Path) -> tuple[dict[str, bool | None], dict[str, str], list[str]]:
    """ref -> labels.spam, ref -> the record without labels.spam (for comparing), duplicated refs."""
    lab, rest, dups = {}, {}, []
    with path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            ref = rec.get("ref")
            if ref in lab:
                dups.append(ref)
                continue
            labels = rec.get("labels") or {}
            lab[ref] = None if labels.get("spam") is None else bool(labels["spam"])
            labels.pop("spam", None)
            rest[ref] = json.dumps(rec, sort_keys=True)
    return lab, rest, dups


def name(spam: bool | None) -> str:
    return "none" if spam is None else ("spam" if spam else "legitimate")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("original", type=Path, help="the tickets file the predictions were made on")
    ap.add_argument("reviewed", type=Path, help="label_update_tickets.py's output")
    ap.add_argument("preds", type=Path, help="spam_models.py's predictions (e.g. preds2.jsonl)")
    ap.add_argument("--out", type=Path, required=True, help="the relabelled predictions (not the input)")
    ap.add_argument("--allow-mismatch", action="store_true",
                    help="go on although the manifest does not tie the two tickets files together")
    args = ap.parse_args()

    if args.out.resolve() in (args.preds.resolve(), args.original.resolve(), args.reviewed.resolve()):
        sys.exit("--out must be a new file: no input is ever overwritten")
    problems: list[str] = []
    fp_orig, fp_rev = fingerprint(args.original, count=True), fingerprint(args.reviewed, count=True)

    man_path = args.reviewed.with_name(args.reviewed.name + ".manifest.json")
    manifest = json.loads(man_path.read_text()) if man_path.exists() else None
    if manifest is None:
        print(f"WARNING: no manifest {man_path}; using the computed label difference only")
    else:
        bad = []
        if (manifest.get("input") or {}).get("sha256") != fp_orig["sha256"]:
            bad.append(f"its input is sha256 {(manifest.get('input') or {}).get('sha256')}, "
                       f"the original file is {fp_orig['sha256']}")
        if (manifest.get("output") or {}).get("sha256") != fp_rev["sha256"]:
            bad.append(f"its output is sha256 {(manifest.get('output') or {}).get('sha256')}, "
                       f"the reviewed file is {fp_rev['sha256']}")
        if bad:
            msg = f"the manifest {man_path} does not tie these files together:\n   " + "\n   ".join(bad)
            if not args.allow_mismatch:
                sys.exit(msg + "\nGive the matching files, or --allow-mismatch after checking.")
            print("WARNING: " + msg)
            problems.extend(bad)

    lab_o, rest_o, dup_o = labels_and_bodies(args.original)
    lab_r, rest_r, dup_r = labels_and_bodies(args.reviewed)
    only_o, only_r = sorted(set(lab_o) - set(lab_r)), sorted(set(lab_r) - set(lab_o))
    if dup_o or dup_r:
        problems.append(f"refs occurring more than once (first occurrence used): original {len(dup_o)}, reviewed {len(dup_r)}")
    if only_o or only_r:
        problems.append(f"{len(only_o)} refs only in the original, {len(only_r)} only in the reviewed file: "
                        f"{', '.join((only_o + only_r)[:5])}")
    other = sorted(r for r in set(lab_o) & set(lab_r) if rest_o[r] != rest_r[r])
    if other:
        problems.append(f"{len(other)} tickets differ in more than labels.spam: {', '.join(other[:5])}")
    changes = {r: (lab_o[r], lab_r[r]) for r in set(lab_o) & set(lab_r) if lab_o[r] != lab_r[r]}
    if manifest is not None:
        listed = {c["ref"]: (c["from"], c["to"]) for c in manifest.get("changes") or []}
        computed = {r: (name(a), name(b)) for r, (a, b) in changes.items()}
        if listed != computed:
            diff = sorted(set(listed.items()) ^ set(computed.items()))
            problems.append(f"the label difference does not match the manifest's {len(listed)} changes: "
                            f"{len(diff)} differ, e.g. {', '.join(str(d[0]) for d in diff[:5])}")

    tmp = args.out.with_name(args.out.name + ".tmp")
    n_rows = applied = already = 0
    foreign: list[str] = []
    per_ref: dict[str, int] = {}
    models: set[str] = set()
    with args.preds.open() as fin, tmp.open("w") as fout:
        for line in fin:
            if not line.strip():
                fout.write(line)
                continue
            n_rows += 1
            row = json.loads(line)
            ref = row.get("ref")
            models.add(row.get("model"))
            keep = line if line.endswith("\n") else line + "\n"
            exp = None if row.get("expected_spam") is None else bool(row["expected_spam"])
            if ref not in changes:
                if ref in lab_o and exp != lab_o[ref]:
                    foreign.append(ref)
                fout.write(keep)
                continue
            old, new = changes[ref]
            if exp == new:
                already += 1
                fout.write(keep)
            elif exp == old:
                row["expected_spam"] = new
                fout.write(dump_like(row, line)[0] + "\n")
                applied += 1
                per_ref[ref] = per_ref.get(ref, 0) + 1
            else:
                foreign.append(ref)
                fout.write(keep)
    os.replace(tmp, args.out)
    if foreign:
        fr = sorted(set(foreign))
        problems.append(f"{len(foreign)} prediction rows ({len(fr)} tickets) have an expected_spam that is not the "
                        f"original label: left as they are, e.g. {', '.join(fr[:5])}")
    no_rows = sorted(r for r in changes if r not in per_ref)

    fp_out = fingerprint(args.out)
    out_man = {"created_at": now(), "tool": "preds_relabel.py", "original": fp_orig, "reviewed": fp_rev,
               "reviewed_manifest": str(man_path) if manifest is not None else None,
               "preds": fingerprint(args.preds), "output": fp_out,
               "counts": {"label_changes": len(changes), "rows": n_rows, "rows_relabelled": applied,
                          "rows_already_reviewed": already, "rows_foreign": len(foreign),
                          "changes_without_rows": len(no_rows)},
               "changes": [{"ref": r, "from": name(a), "to": name(b), "rows": per_ref.get(r, 0)}
                           for r, (a, b) in sorted(changes.items())],
               "problems": problems}
    (args.out.with_name(args.out.name + ".manifest.json")).write_text(json.dumps(out_man, indent=2) + "\n")

    for p in problems:
        print(f"INCONSISTENT: {p}")
    to_legit = sum(1 for a, b in changes.values() if b is False)
    print(f"{len(changes)} reviewed label changes ({to_legit} spam -> legitimate, {len(changes) - to_legit} to spam)")
    print(f"wrote {args.out}: {n_rows} rows of {len(models)} models; {applied} rows relabelled "
          f"({len(per_ref)} tickets), {already} already had the reviewed label")
    if no_rows:
        print(f"NOTE: {len(no_rows)} changed tickets have no relabelled rows (not in the predictions, "
              f"or already reviewed): {', '.join(no_rows[:10])}")
    print(f"manifest: {args.out}.manifest.json")


if __name__ == "__main__":
    main()
