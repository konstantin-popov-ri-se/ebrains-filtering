# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""End-to-end test of the RQ1-RQ3 evaluation scripts on fictitious tickets and a fake local Ollama.

    uv run eval/test_eval_rq.py

Builds a made-up release (no real data) in a temporary folder, serves a fake Ollama on localhost,
and runs spam_llm_score.py, spam_tradeoff.py, routing_report.py and answerability.py (all four
steps), checking their outputs.
"""

from __future__ import annotations

import csv
import json
import random
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
GROUPS = ["Access to EBRAINS", "EBRAINS Collaboratory", "Knowledge Graph", "Routing", "Operations"]
TOPIC_WORDS = {"Access to EBRAINS": "account login register institution", "EBRAINS Collaboratory": "collab lab notebook",
               "Knowledge Graph": "dataset metadata search", "Routing": "question general hello",
               "Operations": "server outage error"}


def make_release(root: Path) -> None:
    rng = random.Random(7)
    recs, qa = [], []
    for i in range(400):
        spam = rng.random() < 0.4
        split = "train" if i < 260 else "test"
        group = rng.choice(GROUPS)
        body = ("cheap offer click now unsubscribe " if spam else f"please help {TOPIC_WORDS[group]} ") + f"item {i}"
        headers = {"spf": "softfail" if spam and rng.random() < 0.2 else "pass", "dkim": "pass",
                   "list_unsubscribe": spam and rng.random() < 0.4, "has_dkim_signature": True}
        recs.append({"schema_version": 1, "ref": f"zammad:{900000 + i}", "split": split,
                     "input": {"subject": "Offer" if spam else f"Help with {group}", "created_at": f"2026-{1 + i % 11:02d}-03T10:00:00+01:00",
                               "contact": {"prior_ticket_count": 0 if spam else rng.choice([0, 0, 1])},
                               "messages": [{"author_role": "customer", "body_text": body, "email_headers": headers},
                                            *([] if spam else [{"author_role": "agent", "body_text": f"Answer about {TOPIC_WORDS[group]}"}])]},
                     "labels": {"spam": spam, "destination": None if spam else group, "label_final": True,
                                "final_state": "closed"}})
        if not spam and split == "train":
            qa.append({"source_ticket": recs[-1]["ref"], "question": body, "answer": f"Answer about {TOPIC_WORDS[group]}",
                       "split": "train", "destination": group})
    (root / "views").mkdir(parents=True)
    (root / "tickets.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (root / "views" / "qa_pairs.jsonl").write_text("".join(json.dumps(q) + "\n" for q in qa))
    (root / "views" / "eval_items.jsonl").write_text("".join(
        json.dumps({"ticket_ref": r["ref"], "expected_spam": r["labels"]["spam"],
                    "expected_destination": r["labels"]["destination"]}) + "\n" for r in recs if r["split"] == "test"))


class FakeOllama(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = json.dumps(body.get("messages", []))
        if self.path.endswith("/generate"):
            resp = {}
        elif "format" in body and "spam" in json.dumps(body["format"]):
            p = 0.97 if "cheap offer" in text else 0.04
            spam = p > 0.5
            resp = {"message": {"content": json.dumps({"spam": spam})}, "prompt_eval_count": 50,
                    "logprobs": [{"token": '{"spam":', "logprob": 0.0},
                                 {"token": " true" if spam else " false", "logprob": -0.01,
                                  "top_logprobs": [{"token": " true", "logprob": __import__("math").log(p)},
                                                   {"token": " false", "logprob": __import__("math").log(1 - p)}]},
                                 {"token": "}", "logprob": 0.0}]}
        else:
            resp = {"message": {"content": "Please see the answer [S1]." if "Answer about" in text else "CANNOT_ANSWER"}}
        data = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)


def run(*args: str) -> str:
    p = subprocess.run([sys.executable, *args], capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(f"FAILED: {' '.join(args)}\n{p.stdout}\n{p.stderr}")
    return p.stdout


def main() -> None:
    srv = HTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}"
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        rel = t / "release"
        make_release(rel)

        # RQ1
        scores = t / "scores.jsonl"
        run(str(HERE / "spam_llm_score.py"), str(rel), "--model", "fake", "--out", str(scores), "--url", url)
        rows = [json.loads(x) for x in scores.open()]
        assert len(rows) == 400 and all(r["score_source"] == "logprobs" for r in rows), "scores from logprobs"
        again = run(str(HERE / "spam_llm_score.py"), str(rel), "--model", "fake", "--out", str(scores), "--url", url)
        assert "0 tickets to score" in again, "resume skips scored tickets"
        out = run(str(HERE / "spam_tradeoff.py"), str(rel / "tickets.jsonl"), "--scores", str(scores),
                  "--json", str(t / "rq1.json"), "--curve-out", str(t / "curve.csv"))
        res = json.loads((t / "rq1.json").read_text())
        ac = res["operating_points"]["llm"]["auto-close"]
        assert ac["fp"] == 0 and ac["recall"] == 1.0, f"perfect fake scorer: {ac}"
        assert 0 < ac["fa_rate_upper95"] < 0.05, "Clopper-Pearson upper bound with 0 false alarms"
        assert res["llm_auc"]["test"] == 1.0
        assert (t / "curve.csv").read_text().startswith("system,split,threshold")
        print("RQ1 ok:", ac["tp"], "spam caught on test, FA upper bound", ac["fa_rate_upper95"])

        # RQ2: a fake system that is right except on Operations, plus the baselines
        preds = t / "preds.jsonl"
        recs = [json.loads(x) for x in (rel / "tickets.jsonl").open()]
        preds.write_text("".join(json.dumps({"model": "fake", "ref": r["ref"], "expected_spam": False,
                                             "expected_destination": r["labels"]["destination"], "pred_spam": False,
                                             "pred_destination": "Routing" if r["labels"]["destination"] == "Operations"
                                             else r["labels"]["destination"]}) + "\n"
                                 for r in recs if r["split"] == "test" and not r["labels"]["spam"]))
        out = run(str(HERE / "routing_report.py"), str(rel), str(preds), "--json", str(t / "rq2.json"),
                  "--confusion-dir", str(t / "conf"))
        res = json.loads((t / "rq2.json").read_text())
        fake = res["systems"]["preds · fake"]
        assert fake["per_role"]["fallback"]["right"] == 0 and fake["per_role"]["topic"]["right"] == fake["per_role"]["topic"]["n"]
        assert res["systems"]["baseline: naive Bayes"]["accuracy"] > res["systems"]["baseline: majority"]["accuracy"]
        assert len(list((t / "conf").glob("*.csv"))) == 3
        print("RQ2 ok: fake", fake["accuracy"], "naive Bayes", res["systems"]["baseline: naive Bayes"]["accuracy"],
              "majority", res["systems"]["baseline: majority"]["accuracy"])

        # RQ3
        ad = t / "ans"
        run(str(HERE / "answerability.py"), "sample", str(rel), "-o", str(ad), "--n", "30", "--overlap", "10")
        assert oct((ad / "sheet.md").stat().st_mode)[-3:] == "600"
        for rater in ("A", "B"):
            rows = list(csv.DictReader((ad / f"labels-{rater}.csv").open()))
            for k, r in enumerate(rows):
                r["answerable"] = ["yes", "partly", "no"][k % 3] if rater == "A" or k % 4 else "no"
                r["reason"] = "" if r["answerable"] == "yes" else "needs-team"
            with (ad / f"labels-{rater}.csv").open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        run(str(HERE / "answerability.py"), "summarize", str(ad / "labels-A.csv"), str(ad / "labels-B.csv"))
        res = json.loads((ad / "answerability-result.json").read_text())
        assert res["share_yes"]["k"] == 10 and "agreement" in res
        run(str(HERE / "answerability.py"), "drafts", str(rel), str(ad / "labels-A.csv"), "-o", str(ad),
            "--model", "fake", "--url", url)
        rows = list(csv.DictReader((ad / "grounding.csv").open()))
        assert len(rows) == 20
        for r in rows:
            if r["abstained"] != "yes":
                r.update(claims="1", supported="1", unsupported="0", contradicted="0", citations_ok="yes", usable="edit")
        with (ad / "grounding.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        run(str(HERE / "answerability.py"), "grounded", str(ad / "grounding.csv"))
        res = json.loads((ad / "grounding-result.json").read_text())
        assert res["fully_grounded"] == res["answered"]
        print("RQ3 ok: kappa", json.loads((ad / "answerability-result.json").read_text())["agreement"],
              "drafts answered", res["answered"], "abstained", res["abstained"])
    srv.shutdown()
    print("all ok")


if __name__ == "__main__":
    main()
