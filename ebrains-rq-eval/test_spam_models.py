# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Test spam_models.py on fictitious tickets with a fake Ollama on localhost (no real data, no real model).

    uv run test_spam_models.py
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from spam_models import auc, p_true, upper95  # noqa: E402


def make_tickets(root: Path) -> tuple[Path, Path]:
    rng = random.Random(3)
    mail, api = [], []
    for i in range(300):
        spam = rng.random() < 0.5
        split = "train" if i < 200 else "test"
        created = f"2026-{1 + i % 12:02d}-05T10:00:00+01:00"
        body = ("Cheap offer, click now " if spam else "Please help me log in to my account ") + str(i)
        msgs = [{"author_role": "customer", "sent_at": f"2026-{1 + i % 12:02d}-05T10:00:04+01:00", "body_text": body}]
        if i % 25 == 0:  # like ex0: original message missing, only later agent messages
            msgs = [{"author_role": "agent", "sent_at": "2026-12-01T10:00:00+01:00", "body_text": "Do something"}]
        rec = {"ref": f"zammad:{i}", "split": split,
               "input": {"subject": "Offer" if spam else "Login", "channel": "email", "created_at": created, "messages": msgs},
               "labels": {"spam": spam, "label_final": True}}
        mail.append(rec)
        if i % 2 == 0:  # API copy with headers
            h = {"list_unsubscribe": spam and rng.random() < 0.4, "spf": "softfail" if spam and rng.random() < 0.1 else "pass",
                 "x_spam_score": rng.gauss(300 if spam else 100, 150)}
            api.append({**rec, "input": {**rec["input"], "messages": [{**msgs[0], "email_headers": h}]}})
    (root / "mail.jsonl").write_text("".join(json.dumps(r) + "\n" for r in mail))
    (root / "api.jsonl").write_text("".join(json.dumps(r) + "\n" for r in api))
    return root / "mail.jsonl", root / "api.jsonl"


class Fake(BaseHTTPRequestHandler):
    calls: list = []

    def log_message(self, *a):
        pass

    def reply(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.endswith("/tags"):
            self.reply({"models": [{"name": "good:1b"}, {"name": "nothink:1b"}, {"name": "llama3.1:8b"}]})
        else:
            self.reply({"models": [{"name": "good:1b", "size": 100, "size_vram": 100}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Fake.calls.append(body.get("model"))
        assert body.get("top_logprobs") in (None, 20), body.get("top_logprobs")
        if body["model"] == "nothink:1b" and "think" in body:
            return self.reply({"error": "think not supported"}, 400)
        if "format" not in body:
            return self.reply({"message": {"content": "ok"}})
        text = body["messages"][-1]["content"]
        p = 0.95 if "Cheap offer" in text else 0.02
        if body["model"] == "nothink:1b":  # no logprobs: score from the answer
            return self.reply({"message": {"content": json.dumps({"spam": p > 0.5})}})
        tok = " true" if p > 0.5 else " false"
        return self.reply({"message": {"content": json.dumps({"spam": p > 0.5})}, "prompt_eval_count": 40, "eval_count": 5,
                           "logprobs": [{"token": '{"', "logprob": 0}, {"token": "spam", "logprob": 0},
                                        {"token": '":', "logprob": 0}, {"token": " ", "logprob": 0},
                                        {"token": tok.strip(), "logprob": -0.01,
                                         "top_logprobs": [{"token": "true", "logprob": math.log(p)},
                                                          {"token": "false", "logprob": math.log(1 - p)}]},
                                        {"token": "}", "logprob": 0}]})


def run(*a: str) -> str:
    p = subprocess.run([sys.executable, "-I", str(HERE / "spam_models.py"), *a], capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(f"FAILED {a}\n{p.stdout}\n{p.stderr}")
    return p.stdout


def main() -> None:
    assert upper95(0, 100) and 0.029 < upper95(0, 100) < 0.031, upper95(0, 100)
    assert auc([(0.9, True), (0.1, False), (0.5, True), (0.5, False)]) == 0.875
    from spam_models import spam_score
    # extreme: P(false) ~ e^-38.5, far below what a probability can show; the log-odds keep it
    sc = spam_score({"logprobs": [{"token": '{"spam":', "logprob": 0}, {"token": " true", "logprob": -1e-17,
                     "top_logprobs": [{"token": " true", "logprob": -1e-17}, {"token": " false", "logprob": -38.5},
                                      {"token": "True", "logprob": -40.0}]}]})
    assert abs(sc["log_odds"] - 38.5) < 0.01 and sc["p_spam"] == 1.0 and sc["bounded"] is None, sc
    # "true" not among the alternatives: its log-probability is at most the lowest returned one
    sc = spam_score({"logprobs": [{"token": '{"spam":', "logprob": 0}, {"token": " false", "logprob": -1e-9,
                     "top_logprobs": [{"token": " false", "logprob": -1e-9}, {"token": " no", "logprob": -22.0},
                                      {"token": "null", "logprob": -25.0}]}]})
    assert sc["bounded"] == "true" and abs(sc["log_odds"] + 25.0) < 1e-6 and sc["n_alternatives"] == 3, sc
    from spam_models import answer_word
    for tok, w in ((" true", "true"), ("True", "true"), ('"true', "true"), (": true", "true"), ("true}", "true"),
                   ("tr", "true"), ("t", "true"), (" FALSE", "false"), ("fa", "false"), ("f", "false"),
                   ("the", None), ("to", None), ("null", None), (" ", None), ("no", None), ("falsehood", None), ('{"spam": true', "true")):
        assert answer_word(tok) == w, (tok, answer_word(tok), w)
    # variants of both words on one position add up
    L = math.log
    sc = spam_score({"logprobs": [{"token": '{"spam":', "logprob": 0}, {"token": " true", "logprob": L(0.5),
                     "top_logprobs": [{"token": " true", "logprob": L(0.5)}, {"token": "true", "logprob": L(0.1)},
                                      {"token": " false", "logprob": L(0.2)}, {"token": "False", "logprob": L(0.1)},
                                      {"token": "the", "logprob": L(0.1)}]}]})
    assert abs(sc["p_spam"] - 0.6 / 0.9) < 1e-9 and abs(sc["p_mass"] - 0.9) < 1e-9 and sc["answer_positions"] == 1, sc
    # a space first: P(true) = P(" true" at 1) + P(" " at 1) * P("true" at 2)
    sc = spam_score({"logprobs": [{"token": '{"spam":', "logprob": 0},
                                  {"token": " ", "logprob": L(0.6), "top_logprobs": [
                                      {"token": " ", "logprob": L(0.6)}, {"token": " true", "logprob": L(0.3)},
                                      {"token": " false", "logprob": L(0.1)}]},
                                  {"token": "false", "logprob": L(0.5), "top_logprobs": [
                                      {"token": "false", "logprob": L(0.5)}, {"token": "true", "logprob": L(0.5)}]}]})
    assert abs(sc["lp_true"] - L(0.3 + 0.6 * 0.5)) < 1e-9 and abs(sc["lp_false"] - L(0.1 + 0.6 * 0.5)) < 1e-9, sc
    assert sc["answer_token"] == "false" and sc["answer_positions"] == 2 and len(sc["alternatives"]) == 2, sc
    # reasoning text before the answer that mentions "spam": the last key counts
    sc = spam_score({"logprobs": [{"token": 'is "spam": maybe ', "logprob": 0}, {"token": '{"spam":', "logprob": 0},
                                  {"token": "true", "logprob": -0.1, "top_logprobs": [
                                      {"token": "true", "logprob": math.log(0.9)}, {"token": "false", "logprob": math.log(0.1)}]}]})
    assert abs(sc["p_spam"] - 0.9) < 1e-9, sc
    assert p_true({"logprobs": [{"token": '{"spam": true', "logprob": -0.1,
                                 "top_logprobs": [{"token": '{"spam": true', "logprob": math.log(0.8)},
                                                  {"token": '{"spam": false', "logprob": math.log(0.2)}]}]}) == 0.8
    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}"
    with tempfile.TemporaryDirectory() as tmp:
        mail, api = make_tickets(Path(tmp))
        preds = Path(tmp) / "preds.jsonl"
        out = run("run", str(mail), str(api), "--models", "good:1b,nothink:1b,missing:7b", "--out", str(preds), "--url", url)
        assert "missing:7b: not installed, skipped" in out
        assert "no first customer message at creation" in out, out
        rows = [json.loads(x) for x in preds.open()]
        good = [r for r in rows if r["model"] == "good:1b"]
        assert len(good) == 288 and all(0 < r["p_spam"] < 1 for r in good), "scores from logprobs"
        assert all(r["log_odds"] is not None and r["score_version"] == "logodds-v2" for r in good)
        assert all(abs(r["log_odds"] - (r["lp_true"] - r["lp_false"])) < 1e-12 for r in good)
        assert all(r["p_spam"] in (0.0, 1.0) for r in rows if r["model"] == "nothink:1b"), "answer scores"
        assert Fake.calls[-1] == "llama3.1:8b", "spam filter model restored"
        out2 = run("run", str(mail), "--models", "good:1b", "--out", str(preds), "--url", url, "--restore-model", "")
        assert "0 to classify" in out2, "resume"
        rep = run("report", str(mail), str(api), "--preds", str(preds), "--json", str(Path(tmp) / "r.json"),
                  "--csv", str(Path(tmp) / "r.csv"))
        res = json.loads((Path(tmp) / "r.json").read_text())
        g = res["models"]["good:1b"]
        assert g["all"]["fp"] == 0 and g["all"]["fn"] == 0 and g["all"]["auc"] == 1.0
        assert g["auto_close"]["test"]["recall"] == 1.0
        assert "this data: bulk-mail headers" in res["header_rules"]
        try:  # refuses non-local servers
            run("run", str(mail), "--models", "good:1b", "--out", str(preds), "--url", "http://example.org:11434")
            raise AssertionError("should refuse")
        except SystemExit as e:
            assert "refusing" in str(e)
        print(rep)
    srv.shutdown()
    print("all ok")


if __name__ == "__main__":
    main()
