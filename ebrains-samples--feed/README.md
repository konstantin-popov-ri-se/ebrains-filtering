# feed-smtp.py

Feeds `.jsonl` collections of Zammad tickets through SMTP, one e-mail per
ticket, for example to see how a spam filter scores them. It selects the same
tickets as the RQ1 evaluation (`ebrains-rq-eval/spam_models.py`).

The script reads all input files first, joins their records by `ref`, and for
each ticket:

1. decides whether it is sent, exactly as `load_tickets()` in `spam_models.py`
   does (see [Which tickets are sent](#which-tickets-are-sent)), and takes its
   `input.subject` and **first customer message**,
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

# The tickets of the RQ1 run (same files, same order as given to spam_models.py)
./feed-smtp.py $D/releases/v1/tickets.jsonl $D/out-api/tickets.jsonl --log results.jsonl

# Continue after the first 500 tickets (= 500 lines in results.jsonl)
./feed-smtp.py tickets.jsonl --skip 500 --log results.jsonl

# Read from stdin
cat tickets.jsonl | ./feed-smtp.py -
```

Progress (`<ref> <message-id>`), the `-v` dialogue and the final
`done: sent=…, rejected=…` summary go to **stderr**; result lines go to
**stdout** or to `--log`.

## Options

| Option | Default | Meaning |
|---|---|---|
| `jsonl` (positional, one or more) | — | input files, joined by `ref`; `-` for stdin |
| `--cmd-file FILE` | `post-cmd.sh` next to the script | file holding the `openssl` command |
| `--mail-from ADDR` | `somebody@ri.se` | envelope sender (`MAIL FROM`) |
| `--rcpt ADDR` | `zammad-agent@ri.se` | envelope recipient (`RCPT TO`) |
| `--to-header TEXT` | value of `--rcpt` | `To:` header |
| `--helo NAME` | `localhost` | name sent with `EHLO` |
| `--domain DOMAIN` | `ri.se` | domain of the generated `From:` addresses |
| `--msgid-domain DOMAIN` | value of `--domain` | domain part of the generated `Message-ID` |
| `--timeout SECONDS` | `30` | how long to wait for each server reply (also covers the TLS handshake) |
| `--delay SECONDS` | `0` | pause between messages |
| `--skip N` | `0` | ignore the first N tickets (one result line each) |
| `--limit N` | all | process at most N tickets |
| `--arrival-window MIN` | `10` | the first customer message must be sent within MIN minutes of `input.created_at` |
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

## Which tickets are sent

The selection is a port of `load_tickets()` in `ebrains-rq-eval/spam_models.py`, so the SMTP
server gets the tickets the RQ1 models were scored on, given the same files in the same order
and the same `--arrival-window` (default 10 in both).

Records are joined by `ref`, across files and within a file:

- the **label** (`labels.spam`, `labels.label_final`) and `split` come from the first record
  whose `labels.spam` isn't `null`;
- the **record to send** is the first one whose *first customer message* (the earliest message
  by `sent_at` with `author_role` `customer`) was sent within `--arrival-window` minutes of that
  record's `input.created_at`, i.e. the message that created the ticket.

A ticket is then sent if all of these hold, checked in this order:

| Condition | `reason` when it fails |
|---|---|
| it is labelled (`labels.spam` is `true` or `false` in some record) | `unlabelled` |
| it is spam, or legitimate with a final label (`label_final`), since a legitimate ticket's group may still change | `legitimate without a final label` |
| it has a record to send (see above) | `no first customer message at creation (spam\|legit)` |
| that message's `body_text`, with quoted (`>`) lines removed, has at least 5 characters | `empty first message (spam\|legit)` |

The `reason` texts of the last two rows are the counters `spam_models.py` prints, so the two
can be compared directly. Nothing else is checked: like `spam_models.py`, a ticket with an
empty subject is kept; its e-mail then has no `Subject:` header.

Each ticket gives one result line, at the file and line of the record sent (or, if none, the
ticket's first record). The body is sent as it is, quoted lines included and not cut at 6000
characters; the cleaning only decides whether the message counts as empty.

## How a record becomes an e-mail

| E-mail | Taken from |
|---|---|
| `From:` | the first customer message's `author`, else `input.contact.name`, else `unknown` |
| `To:` | `--to-header`, else `--rcpt` |
| `Date:` | the first customer message's `sent_at` |
| `Subject:` | `input.subject` (line breaks become spaces; omitted if empty) |
| `Message-ID:` | `<internal_id.UTC-date@domain>`; `ticket_number` or `lineN` if `internal_id` is missing |
| body | the first customer message's `body_text` |

The `From:` address is made from the author's name: letters and digits of the
name, plus `-` and the nickname in parentheses. Accented letters are reduced to
plain ASCII. If the author already is a valid address (`a@b` or `Name <a@b>`),
that address is used.

| `author` | `From:` |
|---|---|
| `person# 27 (JohnK)` | `"person# 27 (JohnK)" <person27-JohnK@ri.se>` |
| `Åsa Ö (asao)` | `=?utf-8?b?…?= <AsaO-asao@ri.se>` |
| `person# 5` | `person# 5 <person5@ri.se>` |

`ex0.json` itself is **skipped** (`no first customer message at creation (legit)`): both its
messages are agent replies, the first sent five months after the ticket was created. With its first message
marked `"author_role": "customer"` and sent at creation (`2025-08-07T12:33:05+02:00`), it
becomes:

```
From: "person# 27 (JohnK)" <person27-JohnK@ri.se>
To: zammad-agent@ri.se
Date: Thu, 07 Aug 2025 12:33:05 +0200
Subject: Sample message subject
Message-ID: <28.20250807103305@ri.se>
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

One JSON object per ticket (and per unreadable line), e.g.:

```json
{"file": "tickets.jsonl", "line": 1, "ref": "zammad:87", "internal_id": 28, "message_id": "<28.20250807103305@ri.se>", "from": "person27-JohnK@ri.se", "spam_label": false, "split": "train", "status": "sent", "code": 250, "reply": "250 2.0.0 queued as Q1"}
{"file": "tickets.jsonl", "line": 5, "ref": "t:3", "internal_id": 103, "message_id": "<103.20261204003523@ri.se>", "from": "unknown@ri.se", "spam_label": true, "split": "test", "status": "rejected", "stage": "END-OF-DATA", "code": 554, "reply": "554 5.7.1 spam", "error": "unexpected reply to end of DATA"}
{"file": "tickets.jsonl", "line": 9, "ref": "t:7", "spam_label": null, "split": null, "status": "skipped", "reason": "unlabelled"}
```

| `status` | Meaning |
|---|---|
| `sent` | the server accepted the message (`250` after the data) |
| `rejected` | the server answered with an unexpected 5xx (or other non-4xx) code; `stage` says at which step (`EHLO`, `MAIL`, `RCPT`, `DATA`, `END-OF-DATA`), `code`/`reply` say what it answered. A spam filter refusing a message shows up here |
| `deferred` | as `rejected`, but a temporary 4xx code, e.g. greylisting or rate limiting: the message was not judged and may be accepted if sent again later |
| `skipped` | not sent, `reason` says why (see [Which tickets are sent](#which-tickets-are-sent)) |
| `error` | a line isn't a JSON object with a `ref`, or the ticket couldn't be turned into an e-mail, or the connection failed / closed / timed out (`code` is `null`; `error` gives the reason and, for a connection, the last lines s_client printed to stderr). A timeout after the data was sent (`stage` `END-OF-DATA`) doesn't tell whether the server kept the message |
| `dry-run` | built but not sent (`file` gives the path with `--out-dir`) |

`spam_label` and `split` are the ticket's label and split as chosen above
(the same as in `spam_models.py`), so the results can be compared with the
labels and the RQ1 predictions directly. A `reply` with a queue id lets you find the message
in the server's logs.

The script exits with `1` if any record ended in `error`, otherwise `0`
(`rejected` and `deferred` don't count as errors). If the command from
`post-cmd.sh` isn't found, it stops at start-up (except with `--dry-run`).

## Caveats

- **Only the first customer message of each ticket is sent.** Agent messages
  and later customer messages in `input.messages` are ignored, and tickets
  whose original message wasn't captured are skipped.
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
  which some servers treat as duplicates.
- **`--delay` is the pause from the end of one SMTP session to the start of
  the next.** Skipped records don't add to it.
- **`--log` appends.** Running twice with the same file adds to it; delete it
  or use a new name for a fresh run.
- **`--skip` and `--limit` count tickets, in order of first appearance**,
  skipped ones and unreadable lines included: `--skip N` continues after a run
  that wrote N result lines (given the same input files).
- **All input is read before the first message is sent**, since a ticket's
  label or message may come from a later line or file. That takes memory in
  proportion to the input.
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
