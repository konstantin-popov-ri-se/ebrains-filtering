# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Test group_models.py and group_report.py on fictitious tickets with a fake Ollama (no real data, no real model).

    python3 test_group_models.py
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
from group_models import group_probs, offered_groups, read_groups_file  # noqa: E402
from group_report import auto_route, mcnemar_p, wilson  # noqa: E402

GROUPS_FILE = """# fictitious test file
Access to EBRAINS: lost access, validate an institution.
Brain atlases: atlases.
Routing: frontline.
Operations: fallback.
Other inquiries: frontline too.
Spam: spam.
"""
# keyword in the message -> group; "Denied" and "Other Inquiries" (data spelling) have no description
TOPICS = {"institution": "Access to EBRAINS", "atlas": "Brain atlases", "hello": "Routing", "jupyter": "Operations",
          "denied": "Access to EBRAINS › Denied access to  EBRAINS", "question": "Other Inquiries"}


def make_tickets(root: Path) -> Path:
    rng = random.Random(5)
    recs = []
    for i in range(240):
        kw = rng.choice(list(TOPICS)) if i % 3 else "institution"
        spam = i % 17 == 0
        created = f"2026-{1 + i % 12:02d}-05T10:00:00+01:00"
        subject = "Request to validate an institution" if kw == "institution" else f"Ticket {i}"
        msgs = [{"author_role": "customer", "sent_at": f"2026-{1 + i % 12:02d}-05T10:00:04+01:00",
                 "body_text": f"Dear helpdesk, about {kw}, number {i}.\n> quoted"}]
        if i % 40 == 1:  # like ex0: only later agent messages
            msgs = [{"author_role": "agent", "sent_at": "2026-12-01T10:00:00+01:00", "body_text": "Do something"}]
        recs.append({"ref": f"zammad:{i}", "split": "train" if i < 160 else "test",
                     "input": {"subject": subject, "channel": "email", "created_at": created, "messages": msgs},
                     "labels": {"spam": spam, "destination": None if spam else TOPICS[kw],
                                "label_final": i % 29 != 0}})
    p = root / "tickets.jsonl"
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs))
    return p


def tokens_for(name: str) -> list[str]:
    """Split a group name into a few tokens, like a tokenizer would."""
    out, i = [], 0
    while i < len(name):
        out.append(name[i:i + 6])
        i += 6
    return out


def fake_logprobs(answer: str, runner: str, p: float, groups: list[str]) -> list[dict]:
    toks = tokens_for(answer)
    lp = [{"token": '{"', "logprob": 0}, {"token": "group", "logprob": 0}, {"token": '":', "logprob": 0},
          {"token": ' "', "logprob": 0}]
    first_alts = [{"token": toks[0], "logprob": math.log(p)}]
    if tokens_for(runner)[0] != toks[0]:
        first_alts.append({"token": tokens_for(runner)[0], "logprob": math.log((1 - p) * 0.9)})
    lp.append({"token": toks[0], "logprob": math.log(p), "top_logprobs": first_alts})
    for t in toks[1:]:
        lp.append({"token": t, "logprob": -1e-6, "top_logprobs": [{"token": t, "logprob": -1e-6}]})
    lp.append({"token": '"}', "logprob": 0, "top_logprobs": [{"token": '"}', "logprob": 0}]})
    return lp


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
            self.reply({"models": [{"name": n} for n in ("good:1b", "noisy:1b", "nothink:1b", "llama3.1:8b")]})
        else:
            self.reply({"models": [{"name": "good:1b", "size": 100, "size_vram": 100}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Fake.calls.append(body.get("model"))
        if body["model"] == "nothink:1b" and "think" in body:
            return self.reply({"error": "think not supported"}, 400)
        if "format" not in body:
            return self.reply({"message": {"content": "ok"}})
        groups = body["format"]["properties"]["group"]["enum"]
        text = body["messages"][-1]["content"]
        assert "Groups:\n- Access to EBRAINS: lost access" in text and "> quoted" not in text
        msg = text.split("Message:\n", 1)[1]
        kw = next(k for k in TOPICS if k in msg)
        truth = next(g for g in groups if g.lower() == TOPICS[kw].lower())
        n = int(msg.rsplit("number ", 1)[1].rstrip("."))
        if body["model"] == "good:1b":
            wrong = kw in ("hello", "question") and n % 2  # half the frontline tickets go elsewhere
            ans = "Access to EBRAINS" if wrong else truth
            p = 0.55 if wrong else 0.97
            runner = truth if wrong else ("Operations" if truth != "Operations" else "Routing")
            return self.reply({"message": {"content": json.dumps({"group": ans})}, "prompt_eval_count": 300,
                               "eval_count": 8, "done_reason": "stop", "logprobs": fake_logprobs(ans, runner, p, groups)})
        ans = truth if n % 3 else "Operations"  # noisy / nothink: no log-probabilities
        return self.reply({"message": {"content": json.dumps({"group": ans})}, "done_reason": "stop"})


def run(script: str, *a: str) -> str:
    p = subprocess.run([sys.executable, "-I", str(HERE / script), *a], capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(f"FAILED {script} {a}\n{p.stdout}\n{p.stderr}")
    return p.stdout


def unit() -> None:
    groups = ["Access to EBRAINS", "Access to EBRAINS › Denied access to  EBRAINS", "Brain atlases", "Routing"]
    L = math.log
    # "Access to EBRAINS" is a prefix of another group: only the closing quote decides
    r = group_probs({"logprobs": [{"token": '{"group": "', "logprob": 0},
                                  {"token": "Access", "logprob": L(0.8), "top_logprobs": [
                                      {"token": "Access", "logprob": L(0.8)}, {"token": "Brain", "logprob": L(0.15)},
                                      {"token": "Rout", "logprob": L(0.05)}]},
                                  {"token": " to EBRAINS", "logprob": 0.0, "top_logprobs": [{"token": " to EBRAINS", "logprob": 0.0}]},
                                  {"token": '"}', "logprob": L(0.75), "top_logprobs": [
                                      {"token": '"}', "logprob": L(0.75)}, {"token": " ›", "logprob": L(0.25)}]}]}, groups)
    assert r["chosen"] == "Access to EBRAINS" and abs(r["p_chosen"] - 0.6) < 1e-9, r
    assert abs(r["probs"]["Access to EBRAINS › Denied access to  EBRAINS"] - 0.2) < 1e-9, r
    assert abs(r["probs"]["Brain atlases"] - 0.15) < 1e-9 and abs(r["probs"]["Routing"] - 0.05) < 1e-9, r
    assert abs(r["p_mass"] - 1.0) < 1e-9 and r["positions"] == 4, r
    # a space and opening quote first, then the value; the last "group" key counts
    r = group_probs({"logprobs": [{"token": 'the "group": maybe', "logprob": 0}, {"token": '{"group":', "logprob": 0},
                                  {"token": ' "', "logprob": L(0.9), "top_logprobs": [{"token": ' "', "logprob": L(0.9)},
                                                                                       {"token": ' "Brain', "logprob": L(0.1)}]},
                                  {"token": "Routing", "logprob": L(0.5), "top_logprobs": [
                                      {"token": "Routing", "logprob": L(0.5)}, {"token": "Brain", "logprob": L(0.5)}]}]}, groups)
    assert r["chosen"] == "Routing" and abs(r["p_chosen"] - 0.45) < 1e-9, r
    assert abs(r["probs"]["Brain atlases"] - (0.1 + 0.45)) < 1e-9, r
    assert group_probs({"message": {"content": "{}"}}, groups) is None
    # groups file: data spelling wins, undescribed data groups offered by name
    offer, notes = offered_groups({"Other inquiries": "x", "Spam": "s"}, {"Other Inquiries", "Routing"}, False, [])
    assert list(offer) == ["Other Inquiries", "Spam", "Routing"] and offer["Routing"] == "", offer
    assert any("data's spelling" in n for n in notes)
    offer, _ = offered_groups({"Routing": "r"}, {"Routing", "PLUS"}, True, [])
    assert list(offer) == ["Routing"]
    # statistics
    lo, hi = wilson(45, 50)
    assert 0.78 < lo < 0.79 and 0.95 < hi < 0.96, (lo, hi)
    assert mcnemar_p(0, 0) == 1.0 and abs(mcnemar_p(0, 6) - 0.03125) < 1e-12
    ar = auto_route([(0.99, True)] * 9 + [(0.6, False), (0.6, True)], [(0.99, True), (0.5, False)], 0.95)
    assert ar["threshold"] == 0.99 and ar["check"]["coverage"] == 0.5 and ar["check"]["accuracy"] == 1.0, ar


def main() -> None:
    unit()
    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        tickets = make_tickets(tmp)
        gf = tmp / "groups.txt"
        gf.write_text(GROUPS_FILE)
        preds = tmp / "preds.jsonl"
        out = run("group_models.py", str(tickets), "--groups-file", str(gf), "--out", str(preds), "--url", url,
                  "--models", "good:1b,noisy:1b,nothink:1b,missing:7b")
        assert "missing:7b: not installed, skipped" in out and "no first customer message at creation" in out, out
        assert "label not final" in out and "taken as 'Other Inquiries'" in out, out
        assert Fake.calls[-1] == "llama3.1:8b", "spam filter model restored"
        rows = [json.loads(x) for x in preds.open()]
        assert not any("text" in r or "subject" in r for r in rows), "no ticket text in predictions"
        good = [r for r in rows if r["model"] == "good:1b"]
        n = len(good)
        assert n > 150 and all(r["p_chosen"] is not None and r["runner_up"] for r in good), good[0]
        assert all(r["pred_group"] for r in rows), "all answers valid"
        assert len([r for r in rows if r["model"] == "nothink:1b"]) == n
        out2 = run("group_models.py", str(tickets), "--groups-file", str(gf), "--out", str(preds), "--url", url,
                   "--models", "good:1b", "--restore-model", "")
        assert "0 to route" in out2, "resume"
        gf.write_text(GROUPS_FILE + "PLUS: a change\n")
        out3 = run("group_models.py", str(tickets), "--groups-file", str(gf), "--out", str(preds), "--url", url,
                   "--models", "good:1b", "--restore-model", "", "--n", "10")
        assert "10 to route" in out3, "a new groups file starts over"
        rep = run("group_report.py", str(preds), "--json", str(tmp / "r.json"), "--csv-dir", str(tmp / "csv"),
                  "--md", str(tmp / "s.md"), "--html", str(tmp / "r.html"))
        res = json.loads((tmp / "r.json").read_text())
        assert res["n_tickets"] == 10 and "other_versions" in res["key"], "latest groups file by default"
        rep = run("group_report.py", str(preds), "--groups-sha", rows[0]["groups_sha"], "--json", str(tmp / "r.json"),
                  "--csv-dir", str(tmp / "csv"), "--md", str(tmp / "s.md"), "--html", str(tmp / "r.html"))
        res = json.loads((tmp / "r.json").read_text())
        g = res["models"]["good:1b"]["all"]
        assert res["n_tickets"] == n and res["best"] == "good:1b", res["best"]
        assert g["roles"]["topic"]["accuracy"] == 1.0 and g["roles"]["frontline"]["accuracy"] < 0.7, g["roles"]
        assert g["top2"]["accuracy"] == 1.0 and g["confidence_auc"] == 1.0, (g["top2"], g["confidence_auc"])
        assert g["auto_route"]["threshold"] == 0.97 and g["auto_route"]["check"]["accuracy"] == 1.0, g["auto_route"]
        assert res["models"]["noisy:1b"]["all"]["vs_best"]["p"] < 0.05
        assert res["templates"]["tickets"] >= 60, res["templates"]
        assert g["template_acc"]["accuracy"] == 1.0
        page = (tmp / "r.html").read_text()
        assert "Ticket routing by local models" in page and "zammad:" not in page, "no refs in the page"
        assert "zammad:" not in (tmp / "s.md").read_text() + (tmp / "r.json").read_text()
        assert (tmp / "csv" / "confusion_good_1b.csv").exists() and (tmp / "csv" / "summary.csv").exists()
        try:
            run("group_models.py", str(tickets), "--groups-file", str(gf), "--out", str(preds), "--url", "http://example.org:11434")
            raise AssertionError("should refuse")
        except SystemExit as e:
            assert "refusing" in str(e)
        print(rep)
        print((tmp / "s.md").read_text())
        (HERE / "out").mkdir(exist_ok=True)
        (HERE / "out" / "test-report.html").write_text(page)
    srv.shutdown()
    print("all ok")


if __name__ == "__main__":
    main()
