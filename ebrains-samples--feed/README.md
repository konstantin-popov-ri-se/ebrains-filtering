# feed-smtp.py

Feeds a `.jsonl` collection of Zammad tickets through SMTP, one e-mail per
ticket, for example to see how a spam filter scores them.

For each JSON line the script:

1. takes `input.subject` and the **first** entry of `input.messages`,
2. turns them into an RFC 5322 e-mail (the same shape as `ex0.msg`),
3. runs the command from `post-cmd.sh` (`openssl s_client … -starttls smtp`)
   **once per e-mail** and holds the SMTP conversation through it, waiting for
   every server reply,
4. writes one JSON result line saying what the server answered.

Files in this directory:

| File | What it is |
|---|---|
| `feed-smtp.py` | the script |
| `post-cmd.sh` | the `openssl s_client` command used to reach the SMTP server |
| `ex0.json` | a sample record (pretty-printed; in the real input each record is one line) |
| `ex0.msg` | the hand-written SMTP session `ex0.json` corresponds to |

## Requirements

- Python 3.8 or later (standard library only)
- `openssl` on the `PATH`

## Usage

```bash
# Look first: build the messages, send nothing, write one .msg file per record
./feed-smtp.py tickets.jsonl --dry-run --out-dir msgs/

# Send one message and watch the SMTP conversation
./feed-smtp.py tickets.jsonl --limit 1 -v

# Send everything, keep the results, one second between messages
./feed-smtp.py tickets.jsonl --log results.jsonl --delay 1

# Continue after line 500
./feed-smtp.py tickets.jsonl --skip 500 --log results.jsonl

# Read from stdin
cat tickets.jsonl | ./feed-smtp.py -
```

Progress (`line N: <ref> <message-id>`), the `-v` dialogue and the final
`done: sent=…, rejected=…` summary go to **stderr**; result lines go to
**stdout** or to `--log`.

## Options

| Option | Default | Meaning |
|---|---|---|
| `jsonl` (positional) | — | input file, `-` for stdin |
| `--cmd-file FILE` | `post-cmd.sh` next to the script | file holding the `openssl` command |
| `--mail-from ADDR` | `somebody@ri.se` | envelope sender (`MAIL FROM`) |
| `--rcpt ADDR` | `zammad-agent@ri.se` | envelope recipient (`RCPT TO`) |
| `--to-header TEXT` | value of `--rcpt` | `To:` header |
| `--helo NAME` | `localhost` | name sent with `EHLO` |
| `--domain DOMAIN` | `ri.se` | domain of the generated `From:` addresses |
| `--msgid-domain DOMAIN` | value of `--domain` | domain part of the generated `Message-ID` |
| `--timeout SECONDS` | `30` | how long to wait for each server reply (also covers the TLS handshake) |
| `--delay SECONDS` | `0` | pause between messages |
| `--skip N` | `0` | ignore the first N lines of the file |
| `--limit N` | all | process at most N records |
| `--dry-run` | off | build messages, send nothing |
| `--out-dir DIR` | — | with `--dry-run`: write `<ref>.msg` files there instead of printing to stderr |
| `--log FILE` | stdout | append result lines to FILE |
| `-v`, `--verbose` | off | print the SMTP dialogue (`C:` / `S:` lines) to stderr |

### The command (`post-cmd.sh`)

The first line of the file that isn't empty or a `#` comment is used as the
command. The flags `-quiet` and `-crlf` are appended if they are missing (see
below). The command used is printed at start-up, e.g.:

```
command: openssl s_client -connect 192.168.2.247:25 -starttls smtp -quiet -crlf
```

If the file doesn't exist, the script falls back to that same command
(`192.168.2.247:25`). To point at another server, edit `post-cmd.sh` or pass
another file with `--cmd-file`.

## How a record becomes an e-mail

| E-mail | Taken from |
|---|---|
| `From:` | `input.messages[0].author`, else `input.contact.name`, else `unknown` |
| `To:` | `--to-header`, else `--rcpt` |
| `Date:` | `input.messages[0].sent_at`, else `input.created_at`, else the current time |
| `Subject:` | `input.subject` (line breaks become spaces; omitted if empty) |
| `Message-ID:` | `<internal_id.UTC-date@domain>`; `ticket_number` or `lineN` if `internal_id` is missing |
| body | `input.messages[0].body_text` |

A record is **skipped** if it has neither a subject nor a first-message body.

The `From:` address is made from the author's name: letters and digits of the
name, plus `-` and the nickname in parentheses. Accented letters are reduced to
plain ASCII. If the author already is an address (`a@b` or `Name <a@b>`), that
address is used.

| `author` | `From:` |
|---|---|
| `person# 27 (JohnK)` | `"person# 27 (JohnK)" <person27-JohnK@ri.se>` |
| `Åsa Ö (asao)` | `=?utf-8?b?…?= <AsaO-asao@ri.se>` |
| `person# 5` | `person# 5 <person5@ri.se>` |

`ex0.json` becomes:

```
From: "person# 27 (JohnK)" <person27-JohnK@ri.se>
To: zammad-agent@ri.se
Date: Tue, 13 Jan 2026 16:57:34 +0100
Subject: Sample message subject
Message-ID: <28.20260113155734@ri.se>
Content-Type: text/plain; charset="us-ascii"
Content-Transfer-Encoding: 7bit
MIME-Version: 1.0

Do something to the group.
And send it to Mr. Tick
```

The SMTP session is `EHLO`, `MAIL FROM`, `RCPT TO`, `DATA`, the message,
`.`, `QUIT`.

## What it fixes compared to `openssl s_client … < ex0.msg`

| Problem | What the script does |
|---|---|
| In interactive mode, s_client treats a line starting with `Q` as "quit", `R` as "renegotiate", `k`/`K` as "key update", so such body lines would break the session | adds `-quiet`, which turns those commands off (and keeps the connection open after input ends until the server answers `QUIT`) |
| SMTP needs CRLF line endings | turns every line ending into LF, then `-crlf` sends CRLF |
| Sending the whole file at once makes the client an "early talker", which servers and spam filters may punish | waits for each reply before sending the next command |
| A body line that is just `.` ends the message early | doubles a leading `.` (dot-stuffing) |
| `person# 27 (JohnK)` unquoted is read as name `person# 27` plus a comment | quotes the display name |
| Non-ASCII text | encodes non-ASCII headers (RFC 2047) and bodies (quoted-printable), so the server needn't support 8-bit |
| No `Message-ID`, which many filters count against a message | builds one from `internal_id` and the date |

## Results

One JSON object per processed line, e.g.:

```json
{"line": 1, "ref": "zammad:87", "internal_id": 28, "message_id": "<28.20260113155734@ri.se>", "from": "person27-JohnK@ri.se", "spam_label": false, "status": "sent", "code": 250, "reply": "250 2.0.0 queued as Q1"}
{"line": 5, "ref": "t:3", "internal_id": 103, "message_id": "<103.20261204003523@ri.se>", "from": "unknown@ri.se", "spam_label": true, "status": "rejected", "stage": "END-OF-DATA", "code": 554, "reply": "554 5.7.1 spam", "error": "unexpected reply to end of DATA"}
```

| `status` | Meaning |
|---|---|
| `sent` | the server accepted the message (`250` after the data) |
| `rejected` | the server answered with an unexpected code; `stage` says at which step (`EHLO`, `MAIL`, `RCPT`, `DATA`, `END-OF-DATA`), `code`/`reply` say what it answered. A spam filter refusing a message shows up here |
| `skipped` | no subject and no first-message body |
| `error` | the line isn't valid JSON, or the connection failed / closed / timed out (`code` is `null`; `error` gives the reason and the last lines s_client printed to stderr) |
| `dry-run` | built but not sent (`file` gives the path with `--out-dir`) |

`spam_label` is copied from `labels.spam`, so the results can be compared
with the labels directly. A `reply` with a queue id lets you find the message
in the server's logs.

The script exits with `1` if any record ended in `error`, otherwise `0`
(`rejected` doesn't count as an error).

## Caveats

- **Only the first message of each ticket is sent.** Later entries in
  `input.messages` are ignored.
- **The envelope sender isn't the `From:` address.** Every message goes out
  with `MAIL FROM:<somebody@ri.se>` but `From:` is a made-up `…@ri.se`
  address. A filter that checks SPF, DKIM or DMARC alignment, or knows which
  `ri.se` addresses exist, will see that, which may affect the scores. Change
  `--mail-from` / `--domain` to suit what you're testing.
- **The server's certificate isn't checked.** s_client reports verification
  failures but carries on. Only use this against a server you trust on a
  network you trust.
- **No SMTP authentication.** The server must accept mail from this host
  without `AUTH`.
- **One new TLS connection per message.** That's slower than one connection
  for all messages, and a server with rate limits may start refusing; use
  `--delay`.
- **Message-IDs can repeat or change.** Two records with the same
  `internal_id` and the same date (to the second) get the same `Message-ID`,
  which some servers treat as duplicates. A record with no `sent_at` and no
  `created_at` is dated with the current time, so its `Message-ID` differs on
  every run.
- **`--log` appends.** Running twice with the same file adds to it; delete it
  or use a new name for a fresh run.
- **`--skip` counts lines, `--limit` counts records.** `--skip` counts every
  line of the file, blank ones included, so it matches the `line` numbers in
  the results. `--limit` counts records processed, including skipped and
  invalid ones.
- **The command isn't run through a shell.** Pipes, variables or `&&` in
  `post-cmd.sh` won't work; only the first command line is used.
- **The envelope addresses and `--helo` must be ASCII.** Other characters
  are replaced with `?`.
- **`EHLO`, not `helo`.** The script greets with `EHLO` (as `ex0.msg` used
  `helo`); after `STARTTLS` the server needs a new greeting either way.
- **Dry-run files are already dot-stuffed, with LF line endings, and named
  after `ref`.** Records with the same `ref` overwrite each other's file. To
  send one by hand:
  `openssl s_client -connect 192.168.2.247:25 -starttls smtp -quiet -crlf < msgs/zammad_87.msg`.
  This doesn't wait for replies, so it has the early-talker problem the script
  avoids.
