#!/usr/bin/env python3
"""Feed .jsonl ticket collections through SMTP, one `openssl s_client` per ticket.

Tickets are selected exactly as load_tickets() in ebrains-rq-eval/spam_models.py
does, so the SMTP server gets the tickets the RQ1 models saw. Several files are
joined by ref: the spam label and split come from the first record that labels
the ticket, the message from the first record whose first customer message (by
sent_at, author_role "customer") was sent within --arrival-window minutes of
input.created_at. A ticket is sent when it is labelled spam, or legitimate with
a final label (labels.label_final), has such a message, and that message has at
least 5 characters once quoted ("> ") lines are removed. Nothing else is checked
(an empty subject is allowed, as in spam_models.py).

The subject and the first customer message become an e-mail like ex0.msg, sent
in a separate invocation of the command from post-cmd.sh.

Compared to piping a .msg file into s_client, this script:
  * adds -quiet (implies -ign_eof), so lines starting with Q/R/k/K are not
    taken as s_client commands, and the session isn't cut at stdin EOF;
  * adds -crlf, after normalising all newlines to LF, so the wire gets CRLF;
  * waits for each SMTP reply before sending the next command (no "early
    talker" pipelining);
  * dot-stuffs body lines that start with ".";
  * quotes display names ("person# 27 (JohnK)" would otherwise be parsed as
    name + comment), RFC 2047-encodes non-ASCII headers, QP-encodes non-ASCII
    bodies;
  * synthesises a Message-ID from internal_id and the message date.

Results are written as one JSON object per ticket (to stdout or --log).

Examples:
  ./feed-smtp.py tickets.jsonl --dry-run --out-dir /tmp/msgs   # nothing sent
  ./feed-smtp.py releases/v1/tickets.jsonl out-api/tickets.jsonl --log results.jsonl
"""

import argparse
import json
import os
import queue
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import unicodedata
from datetime import datetime, timezone
from email import policy as email_policy
from email.errors import HeaderParseError
from email.headerregistry import Address
from email.message import EmailMessage
from email.utils import format_datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CMD = "openssl s_client -connect 192.168.2.247:25 -starttls smtp"
REQUIRED_FLAGS = ["-quiet", "-crlf"]


# --------------------------------------------------------------------------
# command

def load_cmd(path):
    """First non-comment line of post-cmd.sh, plus the flags we rely on."""
    line = DEFAULT_CMD
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for raw in f:
                s = raw.strip()
                if s and not s.startswith("#"):
                    line = s
                    break
    argv = shlex.split(line)
    for flag in REQUIRED_FLAGS:
        if flag not in argv:
            argv.append(flag)
    return argv


# --------------------------------------------------------------------------
# message construction

MIN_BODY_CHARS = 5  # as load_tickets() in ebrains-rq-eval/spam_models.py


def parse_dt(s):
    if not s:
        return None
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None


def ascii_fold(s):
    """'Åsa Ö' -> 'Asa O'"""
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def valid_address(display, addr):
    try:
        return Address(display_name=display, addr_spec=addr)
    except (ValueError, HeaderParseError):
        return None


def author_to_address(author, domain):
    """'person# 27 (JohnK)' -> ('person# 27 (JohnK)', 'person27-JohnK@<domain>')."""
    author = " ".join((author or "").split())  # no line breaks in a header
    m = re.search(r"<\s*([^<>\s@]+@[^<>\s]+)\s*>", author)
    if m:  # already "Name <addr>"
        display = author[: m.start()].strip().strip('"')
        if valid_address(display, m.group(1)):
            return display, m.group(1)
    elif re.fullmatch(r"[^\s@]+@[^\s@]+", author) and valid_address("", author):  # bare address
        return "", author
    m = re.fullmatch(r"(.*?)\s*(?:\(([^()]*)\))?", author)
    name, nick = (m.group(1), m.group(2)) if m else (author, None)
    local = re.sub(r"[^A-Za-z0-9]", "", ascii_fold(name))
    if nick:
        nick = re.sub(r"[^A-Za-z0-9_-]", "", ascii_fold(nick))  # no dots: "a..b" isn't a valid local part
        if nick:
            local = f"{local}-{nick}" if local else nick
    return author, f"{local or 'unknown'}@{domain}"


def normalise_newlines(s):
    return s.replace("\r\n", "\n").replace("\r", "\n")


def first_customer(inp):
    """First message by sent_at written by the customer (as in spam_models.py)."""
    msgs = [m for m in inp.get("messages") or [] if isinstance(m, dict)]
    msgs.sort(key=lambda m: m.get("sent_at") or "")
    return next((m for m in msgs if m.get("author_role") == "customer"), None)


def clean(text):
    """Quoted lines removed, blank runs collapsed (as in spam_models.py)."""
    text = re.sub(r"(?m)^>.*$", "", text or "")
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def aware(dt):
    return dt.replace(tzinfo=timezone.utc) if dt and dt.tzinfo is None else dt


def subject_of(rec):
    inp = rec.get("input") or {}
    return normalise_newlines(inp.get("subject") or "").replace("\n", " ").strip()


def arrived_at_creation(rec, first, window_min):
    created = aware(parse_dt((rec.get("input") or {}).get("created_at")))
    sent = aware(parse_dt(first.get("sent_at")))
    return bool(created and sent and abs((sent - created).total_seconds()) <= window_min * 60)


def read_records(paths):
    """Yield (path, line number, record or None, error) for every non-blank line."""
    for path in paths:
        f = sys.stdin if path == "-" else open(path, encoding="utf-8")
        try:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    if not isinstance(rec, dict) or "ref" not in rec:
                        raise ValueError("not a ticket record (no ref)")
                    yield path, lineno, rec, None
                except ValueError as e:
                    yield path, lineno, None, f"bad record: {type(e).__name__}: {e}"
        finally:
            if f is not sys.stdin:
                f.close()


def load_tickets(paths, window_min):
    """Tickets in order of first appearance, as load_tickets() in spam_models.py selects them.

    Each is a dict with ref, spam, split, rec (the record to send, or None), path, line and
    reason (None if the ticket is sent). Unreadable lines come back as dicts with an error.
    """
    raw = {}
    out = []
    for path, lineno, rec, err in read_records(paths):
        if err:
            out.append({"path": path, "line": lineno, "error": err})
            continue
        t = raw.get(rec["ref"])
        if t is None:
            t = raw[rec["ref"]] = {"ref": rec["ref"], "spam": None, "split": None,
                                   "label_final": False, "rec": None, "path": path, "line": lineno}
            out.append(t)
        lab = rec.get("labels") or {}
        if lab.get("spam") is not None and t["spam"] is None:
            t.update(spam=bool(lab["spam"]), split=rec.get("split"),
                     label_final=bool(lab.get("label_final")))
        first = first_customer(rec.get("input") or {})
        if first and t["rec"] is None and arrived_at_creation(rec, first, window_min):
            t.update(rec=rec, path=path, line=lineno)
    for t in out:
        if "error" in t:
            continue
        cls = "spam" if t["spam"] else "legit"
        if t["spam"] is None:
            t["reason"] = "unlabelled"
        elif not (t["spam"] or t["label_final"]):
            t["reason"] = "legitimate without a final label"
        elif t["rec"] is None:
            t["reason"] = f"no first customer message at creation ({cls})"
        elif len(clean(normalise_newlines(
                first_customer(t["rec"]["input"]).get("body_text") or ""))) < MIN_BODY_CHARS:
            t["reason"] = f"empty first message ({cls})"
        else:
            t["reason"] = None
    return out


def build_message(t, args):
    """(info dict, RFC 5322 text with LF newlines) for a selected ticket."""
    rec = t["rec"]
    inp = rec.get("input") or {}
    subject = subject_of(rec)
    first = first_customer(inp)
    body = normalise_newlines(first.get("body_text") or "")

    author = first.get("author") or (inp.get("contact") or {}).get("name") or "unknown"
    display, addr = author_to_address(author, args.domain)
    dt = aware(parse_dt(first.get("sent_at")))

    iid = rec.get("internal_id")
    if iid is None:
        iid = rec.get("ticket_number") or f"line{t['line']}"
    msgid_left = re.sub(r"[^A-Za-z0-9.-]", "", f"{iid}.{dt.astimezone(timezone.utc):%Y%m%d%H%M%S}")
    message_id = f"<{msgid_left}@{args.msgid_domain or args.domain}>"

    msg = EmailMessage(policy=email_policy.default)
    msg["From"] = Address(display_name=display, addr_spec=addr)
    msg["To"] = args.to_header or args.rcpt
    msg["Date"] = format_datetime(dt)
    if subject:  # spam_models.py keeps tickets without a subject; the e-mail then has none
        msg["Subject"] = subject
    msg["Message-ID"] = message_id

    if body and not body.endswith("\n"):
        body += "\n"
    if body.isascii() and all(len(l) <= 998 for l in body.split("\n")):
        msg.set_content(body, charset="us-ascii", cte="7bit")
    else:
        msg.set_content(body, charset="utf-8", cte="quoted-printable")

    text = msg.as_string(policy=email_policy.default.clone(linesep="\n", utf8=False))
    info = {
        "ref": rec.get("ref"),
        "internal_id": rec.get("internal_id"),
        "message_id": message_id,
        "from": addr,
        "spam_label": t["spam"],
        "split": t["split"],
    }
    return info, text


def dot_stuff(text):
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return "".join(("." + l if l.startswith(".") else l) + "\n" for l in lines)


def transcript(args, text):
    """The whole session as a .msg file (like ex0.msg), for --dry-run."""
    return (f"EHLO {args.helo}\nMAIL FROM:<{args.mail_from}>\nRCPT TO:<{args.rcpt}>\n"
            f"DATA\n{dot_stuff(text)}.\nQUIT\n")


# --------------------------------------------------------------------------
# SMTP over openssl s_client

class SMTPFailure(Exception):
    def __init__(self, msg, code=None, lines=None):
        super().__init__(msg)
        self.code = code
        self.lines = lines or []


class SClientSession:
    def __init__(self, argv, timeout, verbose):
        self.timeout = timeout
        self.verbose = verbose
        self.stderr_lines = []
        self.q = queue.Queue()
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE)
        threading.Thread(target=self._pump_out, daemon=True).start()
        threading.Thread(target=self._pump_err, daemon=True).start()

    def _pump_out(self):
        for raw in iter(self.p.stdout.readline, b""):
            self.q.put(raw.decode("utf-8", "replace").rstrip("\r\n"))
        self.q.put(None)

    def _pump_err(self):
        for raw in iter(self.p.stderr.readline, b""):
            self.stderr_lines.append(raw.decode("utf-8", "replace").rstrip("\r\n"))

    def _stderr_tail(self):
        err = "; ".join(self.stderr_lines[-3:])
        return f": {err}" if err else ""

    def _log(self, s):
        if self.verbose:
            print(s, file=sys.stderr)

    def send(self, data):
        for l in data.rstrip("\n").split("\n")[:3 if len(data) > 200 else None]:
            self._log(f"  C: {l}")
        try:
            self.p.stdin.write(data.encode("ascii", "replace"))
            self.p.stdin.flush()
        except BrokenPipeError:
            raise SMTPFailure("connection closed (broken pipe)")

    def reply(self):
        lines = []
        deadline = time.monotonic() + self.timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SMTPFailure("timeout waiting for server reply" + self._stderr_tail(),
                                  lines=lines)
            try:
                line = self.q.get(timeout=remaining)
            except queue.Empty:
                continue
            if line is None:
                time.sleep(0.1)  # let the stderr thread catch up with s_client's last words
                raise SMTPFailure("connection closed" + self._stderr_tail(), lines=lines)
            self._log(f"  S: {line}")
            m = re.match(r"(\d{3})([ -])", line)
            if not m:
                continue  # not an SMTP reply line (s_client chatter)
            lines.append(line)
            if m.group(2) == " ":
                return int(m.group(1)), lines

    def command(self, data, expect, what=None):
        self.send(data)
        code, lines = self.reply()
        if code not in expect:
            raise SMTPFailure(f"unexpected reply to {what or data.split(chr(10))[0]}",
                              code=code, lines=lines)
        return code, lines

    def close(self):
        try:
            self.p.stdin.close()
        except OSError:
            pass
        try:
            self.p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()


def send_one(argv, args, text):
    try:
        s = SClientSession(argv, args.timeout, args.verbose)
    except OSError as e:
        return {"status": "error", "stage": "CONNECT", "code": None, "reply": None,
                "error": f"cannot run {argv[0]}: {e}"}
    stage = "EHLO"
    try:
        s.command(f"EHLO {args.helo}\n", {250})
        stage = "MAIL"
        s.command(f"MAIL FROM:<{args.mail_from}>\n", {250})
        stage = "RCPT"
        s.command(f"RCPT TO:<{args.rcpt}>\n", {250, 251})
        stage = "DATA"
        s.command("DATA\n", {354})
        stage = "END-OF-DATA"
        code, lines = s.command(dot_stuff(text) + ".\n", {250}, "end of DATA")
        result = {"status": "sent", "code": code, "reply": " ".join(lines)}
        try:
            s.command("QUIT\n", {221})
        except SMTPFailure:
            pass  # message is already accepted
        return result
    except SMTPFailure as e:
        status = ("error" if e.code is None else
                  "deferred" if 400 <= e.code < 500 else "rejected")
        result = {"status": status, "stage": stage, "code": e.code,
                  "reply": " ".join(e.lines) or None, "error": str(e)}
        if e.code is not None:
            try:
                s.command("QUIT\n", {221})
            except SMTPFailure:
                pass
        return result
    finally:
        s.close()


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jsonl", nargs="+",
                    help="input .jsonl file(s), joined by ref as in spam_models.py ('-' for stdin)")
    ap.add_argument("--cmd-file", default=os.path.join(SCRIPT_DIR, "post-cmd.sh"),
                    help="file holding the openssl command (default: post-cmd.sh next to this script)")
    ap.add_argument("--mail-from", default="somebody@ri.se", help="envelope sender")
    ap.add_argument("--rcpt", default="zammad-agent@ri.se", help="envelope recipient")
    ap.add_argument("--to-header", help="To: header (default: --rcpt)")
    ap.add_argument("--helo", default="localhost")
    ap.add_argument("--domain", default="ri.se", help="domain for generated From: addresses")
    ap.add_argument("--msgid-domain", help="domain for Message-ID (default: --domain)")
    ap.add_argument("--timeout", type=float, default=30, help="seconds to wait per SMTP reply")
    ap.add_argument("--delay", type=float, default=0, help="seconds to sleep between messages")
    ap.add_argument("--skip", type=int, default=0,
                    help="skip the first N tickets (= result lines of an earlier run)")
    ap.add_argument("--limit", type=int, help="process at most N tickets")
    ap.add_argument("--arrival-window", type=float, default=10,
                    help="minutes between ticket creation and its first customer message "
                         "(default %(default)s, as in spam_models.py)")
    ap.add_argument("--dry-run", action="store_true", help="build messages but send nothing")
    ap.add_argument("--out-dir", help="with --dry-run: write <ref>.msg files here (default: stderr)")
    ap.add_argument("--log", help="write per-record JSON results here (default: stdout)")
    ap.add_argument("-v", "--verbose", action="store_true", help="show the SMTP dialogue on stderr")
    args = ap.parse_args()
    if args.out_dir and not args.dry_run:
        ap.error("--out-dir needs --dry-run")

    argv = load_cmd(args.cmd_file)
    print(f"command: {shlex.join(argv)}", file=sys.stderr)
    if not args.dry_run and shutil.which(argv[0]) is None:
        sys.exit(f"{argv[0]}: command not found")
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)

    tickets = load_tickets(args.jsonl, args.arrival_window)
    log = open(args.log, "a", encoding="utf-8") if args.log else sys.stdout
    counts = {}
    last_send = None
    todo = tickets[args.skip:]
    if args.limit is not None:
        todo = todo[:args.limit]
    try:
        for t in todo:
            result = {"file": t["path"], "line": t["line"]}
            if "error" in t:
                result.update(status="error", error=t["error"])
            elif t["reason"]:
                result.update(ref=t["ref"], spam_label=t["spam"], split=t["split"],
                              status="skipped", reason=t["reason"])
            else:
                try:
                    info, text = build_message(t, args)
                except Exception as e:  # one bad record mustn't stop the run
                    info, text = None, None
                    result.update(ref=t["ref"], status="error",
                                  error=f"bad record: {type(e).__name__}: {e}")
                if info is not None:
                    result.update(info)
                    if args.dry_run:
                        msg_text = transcript(args, text)
                        if args.out_dir:
                            name = re.sub(r"[^A-Za-z0-9._-]", "_", str(info["ref"]))
                            path = os.path.join(args.out_dir, name + ".msg")
                            with open(path, "w", encoding="utf-8") as f:
                                f.write(msg_text)
                            result.update(status="dry-run", file=path)
                        else:
                            sys.stderr.write(f"----- {info['ref']} -----\n{msg_text}")
                            result.update(status="dry-run")
                    else:
                        if last_send is not None and args.delay:
                            time.sleep(max(0, last_send + args.delay - time.monotonic()))
                        print(f"{info['ref']} {info['message_id']}", file=sys.stderr)
                        result.update(send_one(argv, args, text))
                        last_send = time.monotonic()
            counts[result["status"]] = counts.get(result["status"], 0) + 1
            log.write(json.dumps(result, ensure_ascii=False) + "\n")
            log.flush()
    finally:
        if log is not sys.stdout:
            log.close()
    print("done: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())), file=sys.stderr)
    return 0 if not counts.get("error") else 1


if __name__ == "__main__":
    sys.exit(main())
