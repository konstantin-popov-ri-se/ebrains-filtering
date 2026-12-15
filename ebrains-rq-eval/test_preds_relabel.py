# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Test preds_relabel.py on fictitious tickets and predictions (no real data).

    python3 test_preds_relabel.py

Runs the real review chain's last step (label_update_tickets.py) to get a reviewed file and its
manifest, then checks: only expected_spam of the changed tickets changes, in every model's rows;
other lines byte for byte; a second pass on the relabelled file changes nothing; files the manifest
does not tie together are refused; rows from other data are reported and left alone; spam_report.py
reads the output.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(tool: str, args: list, ok: bool = True) -> subprocess.CompletedProcess:
    out = subprocess.run([sys.executable, "-I", str(HERE / tool), *map(str, args)], capture_output=True, text=True,
                         timeout=120)
    assert (out.returncode == 0) == ok, (tool, out.returncode, out.stdout[-2000:], out.stderr[-2000:])
    return out


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        tks = [{"ref": f"zammad:{i}", "split": "test" if i % 3 else "train", "input": {"subject": f"s{i}"},
                "labels": {"spam": i <= 20, "label_final": True}} for i in range(1, 41)]
        src = t / "tickets.jsonl"
        src.write_text("".join(json.dumps(x) + "\n" for x in tks))
        dec = t / "d.jsonl"
        header = {"type": "header", "format": 1, "created_at": "2026-12-15T00:00:00+00:00", "lineage": None,
                  "tickets": {"path": str(src), "size": src.stat().st_size,
                              "sha256": hashlib.sha256(src.read_bytes()).hexdigest(), "count": 40}}
        decs = [("zammad:3", "spam", "legitimate"), ("zammad:7", "spam", "spam"), ("zammad:30", "legitimate", "spam"),
                ("zammad:45", "legitimate", "spam")]  # zammad:45 is not in the tickets file: not applied
        dec.write_text(json.dumps(header) + "\n" + "".join(
            json.dumps({"type": "decision", "at": "2026-12-15T00:00:01+00:00", "ref": r, "original": o, "label": n})
            + "\n" for r, o, n in decs))
        rev = t / "tickets-reviewed.jsonl"
        run("label_update_tickets.py", [src, "--decisions", dec, "--out", rev])

        preds = t / "preds2.jsonl"
        rows = []
        for m in ("a:1b", "b:2b"):
            for x in tks:
                i = int(x["ref"].split(":")[1])
                lo = (3.0 if i <= 20 else -3.0) + (i % 5) * 0.1
                rows.append({"model": m, "ref": x["ref"], "split": x["split"], "expected_spam": x["labels"]["spam"],
                             "pred_spam": lo > 0, "p_spam": 1 / (1 + 2.718281828 ** -lo), "log_odds": lo,
                             "prompt_version": "spam-v1", "score_version": "logodds-v2", "latency_s": 0.1})
        rows[11]["expected_spam"] = not rows[11]["expected_spam"]  # zammad:12 of a:1b from other data
        preds.write_text("".join(json.dumps(r) + "\n" for r in rows))
        before = preds.read_bytes()

        out = t / "preds2-reviewed.jsonl"
        run("preds_relabel.py", [src, rev, preds, "--out", preds], ok=False)
        r = run("preds_relabel.py", [src, rev, preds, "--out", out])
        assert "2 reviewed label changes (1 spam -> legitimate, 1 to spam)" in r.stdout, r.stdout
        assert "4 rows relabelled (2 tickets)" in r.stdout and "INCONSISTENT: 1 prediction rows (1 tickets)" in r.stdout
        a, b = before.decode().splitlines(True), out.read_text().splitlines(True)
        assert len(a) == len(b) == 80 and preds.read_bytes() == before
        for x, y in zip(a, b):
            rx, ry = json.loads(x), json.loads(y)
            if rx["ref"] in ("zammad:3", "zammad:30"):
                rx["expected_spam"] = not rx["expected_spam"]
                assert y == json.dumps(rx) + "\n", "only expected_spam changes, in the input's style"
            else:
                assert x == y
        man = json.loads((t / "preds2-reviewed.jsonl.manifest.json").read_text())
        assert man["counts"]["rows_relabelled"] == 4 and {c["ref"] for c in man["changes"]} == {"zammad:3", "zammad:30"}
        assert man["output"]["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()

        # applying it again to the relabelled file changes nothing
        out2 = t / "again.jsonl"
        r = run("preds_relabel.py", [src, rev, out, "--out", out2])
        assert "0 rows relabelled" in r.stdout and "4 already had the reviewed label" in r.stdout and out2.read_bytes() == out.read_bytes()

        # the reviewed file given as the original: the manifest does not tie them together
        r = run("preds_relabel.py", [rev, rev, preds, "--out", t / "x.jsonl"], ok=False)
        assert "does not tie these files together" in r.stderr, r.stderr
        r = run("preds_relabel.py", [rev, rev, preds, "--out", t / "x.jsonl", "--allow-mismatch"])
        assert "0 reviewed label changes" in r.stdout and "WARNING" in r.stdout

        # spam_report reads the result
        r = run("spam_report.py", [out, "--reference", "a:1b"])
        assert "5b." in r.stdout
    print("all ok")


if __name__ == "__main__":
    main()
