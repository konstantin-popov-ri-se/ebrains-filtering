#!/usr/bin/env python3
"""Feed a .jsonl ticket collection through SMTP, one `openssl s_client` per record.

For each JSON line, the first entry of input.messages (plus input.subject) is
turned into an e-mail like ex0.msg and sent in a separate invocation of the
command from post-cmd.sh. Records with neither a subject nor a first-message
body are skipped.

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

Results are written as one JSON object per record (to stdout or --log).

Examples:
  ./feed-smtp.py tickets.jsonl --dry-run --out-dir /tmp/msgs   # nothing sent
  ./feed-smtp.py tickets.jsonl --log results.jsonl
"""

import argparse
import json
import os
import queue
import re
import shlex
import subprocess
import sys
import threading
import time
import unicodedata
from datetime import datetime, timezone
from email import policy as email_policy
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


def author_to_address(author, domain):
    """'person# 27 (JohnK)' -> ('person# 27 (JohnK)', 'person27-JohnK@<domain>')."""
    author = (author or "").strip()
    m = re.search(r"<\s*([^<>\s@]+@[^<>\s]+)\s*>", author)
    if m:  # already "Name <addr>"
        return author[: m.start()].strip().strip('"'), m.group(1)
    if re.fullmatch(r"[^\s@]+@[^\s@]+", author):  # bare address
        return "", author
    m = re.fullmatch(r"(.*?)\s*(?:\(([^()]*)\))?", author)
    name, nick = (m.group(1), m.group(2)) if m else (author, None)
    local = re.sub(r"[^A-Za-z0-9]", "", ascii_fold(name))
    if nick:
        nick = re.sub(r"[^A-Za-z0-9._-]", "", ascii_fold(nick))
        if nick:
            local = f"{local}-{nick}" if local else nick
    return author, f"{local or 'unknown'}@{domain}"


def normalise_newlines(s):
    return s.replace("\r\n", "\n").replace("\r", "\n")


def build_message(rec, args, lineno):
    """Return (info dict, RFC 5322 text with LF newlines), or None to skip."""
    inp = rec.get("input") or {}
    subject = normalise_newlines(inp.get("subject") or "").replace("\n", " ").strip()
    msgs = inp.get("messages") or []
    first = msgs[0] if msgs and isinstance(msgs[0], dict) else {}
    body = normalise_newlines(first.get("body_text") or "")
    if not subject and not body.strip():
        return None

    author = first.get("author") or (inp.get("contact") or {}).get("name") or "unknown"
    display, addr = author_to_address(author, args.domain)
    dt = (parse_dt(first.get("sent_at")) or parse_dt(inp.get("created_at"))
          or datetime.now(timezone.utc))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    iid = rec.get("internal_id")
    if iid is None:
        iid = rec.get("ticket_number") or f"line{lineno}"
    msgid_left = re.sub(r"[^A-Za-z0-9.-]", "", f"{iid}.{dt.astimezone(timezone.utc):%Y%m%d%H%M%S}")
    message_id = f"<{msgid_left}@{args.msgid_domain or args.domain}>"

    msg = EmailMessage(policy=email_policy.default)
    msg["From"] = Address(display_name=display, addr_spec=addr)
    msg["To"] = args.to_header or args.rcpt
    msg["Date"] = format_datetime(dt)
    if subject:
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
        "spam_label": (rec.get("labels") or {}).get("spam"),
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
                raise SMTPFailure("timeout waiting for server reply", lines=lines)
            try:
                line = self.q.get(timeout=remaining)
            except queue.Empty:
                continue
            if line is None:
                err = "; ".join(self.stderr_lines[-3:])
                raise SMTPFailure(f"connection closed{': ' + err if err else ''}", lines=lines)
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
    s = SClientSession(argv, args.timeout, args.verbose)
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
        status = "rejected" if e.code is not None else "error"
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
    ap.add_argument("jsonl", help="input .jsonl file ('-' for stdin)")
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
    ap.add_argument("--skip", type=int, default=0, help="skip the first N lines")
    ap.add_argument("--limit", type=int, help="process at most N lines")
    ap.add_argument("--dry-run", action="store_true", help="build messages but send nothing")
    ap.add_argument("--out-dir", help="with --dry-run: write <ref>.msg files here (default: stdout)")
    ap.add_argument("--log", help="write per-record JSON results here (default: stdout)")
    ap.add_argument("-v", "--verbose", action="store_true", help="show the SMTP dialogue on stderr")
    args = ap.parse_args()

    argv = load_cmd(args.cmd_file)
    print(f"command: {shlex.join(argv)}", file=sys.stderr)
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)

    src = sys.stdin if args.jsonl == "-" else open(args.jsonl, encoding="utf-8")
    log = open(args.log, "a", encoding="utf-8") if args.log else sys.stdout
    counts = {}
    processed = 0
    try:
        for lineno, line in enumerate(src, 1):
            if lineno <= args.skip:
                continue
            if args.limit is not None and processed >= args.limit:
                break
            if not line.strip():
                continue
            processed += 1
            result = {"line": lineno}
            try:
                rec = json.loads(line)
                built = build_message(rec, args, lineno)
            except (json.JSONDecodeError, AttributeError, TypeError) as e:
                built, rec = None, None
                result.update(status="error", error=f"bad record: {e}")
            if rec is not None and built is None:
                result.update(ref=rec.get("ref"), status="skipped",
                              error="no subject and no first-message body")
            elif built is not None:
                info, text = built
                result.update(info)
                if args.dry_run:
                    t = transcript(args, text)
                    if args.out_dir:
                        name = re.sub(r"[^A-Za-z0-9._-]", "_", str(info["ref"] or f"line{lineno}"))
                        path = os.path.join(args.out_dir, name + ".msg")
                        with open(path, "w", encoding="utf-8") as f:
                            f.write(t)
                        result.update(status="dry-run", file=path)
                    else:
                        sys.stderr.write(f"----- line {lineno} ({info['ref']}) -----\n{t}")
                        result.update(status="dry-run")
                else:
                    if processed > 1 and args.delay:
                        time.sleep(args.delay)
                    print(f"line {lineno}: {info['ref']} {info['message_id']}", file=sys.stderr)
                    result.update(send_one(argv, args, text))
            counts[result["status"]] = counts.get(result["status"], 0) + 1
            log.write(json.dumps(result, ensure_ascii=False) + "\n")
            log.flush()
    finally:
        if src is not sys.stdin:
            src.close()
        if log is not sys.stdout:
            log.close()
    print("done: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())), file=sys.stderr)
    return 0 if not counts.get("error") else 1


if __name__ == "__main__":
    sys.exit(main())
