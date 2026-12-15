# Local LLM email spam-filtering agent

A dependency-free Python service that:

1. Polls an IMAP mailbox (by default, `UNSEEN` messages).
2. Classifies each message with a local model served by **Ollama**.
3. Adds spam classification headers to the original email.
4. Forwards legitimate mail and spam to separate addresses through SMTP.
5. Marks the source message as seen only after successful SMTP forwarding.

The agent treats email content as untrusted data and instructs the model not to follow instructions inside messages. Mail is truncated before classification to bound model input size.

## Requirements

- Python 3.11 or newer (no third-party Python packages).
- The companion **`/ollama-strix-halo`** Docker service, or another compatible Ollama server.
- IMAP and SMTP accounts. App passwords may be required by your provider.

## 1. Start the shared local model

Start the ROCm-enabled Ollama container and download the default model:

```bash
cd /ollama-strix-halo
cp .env.example .env        # if not already configured
make up
make pull MODEL=llama3.1:8b
make test MODEL=llama3.1:8b
```

Host execution connects to that container at `http://127.0.0.1:11434`. You can select another installed model by changing `OLLAMA_MODEL`. On the Ryzen AI MAX+ 395 target, verify GPU offload with `ollama ps` as described in the Ollama project's README.

## 2. Configure the agent

```bash
cp .env.example .env
chmod 600 .env
# Edit .env with your mailbox, SMTP, and forwarding settings.
```

At minimum, set:

- `IMAP_HOST`, `IMAP_USERNAME`, and usually `IMAP_PASSWORD`.
- `SMTP_HOST`, `SMTP_FROM`, and any required SMTP login credentials.
- `HAM_FORWARD_ADDRESS` and `SPAM_FORWARD_ADDRESS`.
- `OLLAMA_MODEL` to a model installed in Ollama.

Do not commit `.env`; it contains credentials.

## 3. Test safely

A dry run fetches and classifies mail but **does not forward it or mark it seen**:

```bash
python spam_filter_agent.py --once --dry-run
```

Then process one batch for real:

```bash
python spam_filter_agent.py --once
```

Run continuously:

```bash
python spam_filter_agent.py
```

Messages that fail classification or forwarding are left unseen and retried in later batches. After `MAX_MESSAGE_ATTEMPTS` failures (default 3) a message is skipped, so it can no longer take batch slots from new mail; the log says so with a warning. Skipped messages are remembered in memory only: they are tried again after a restart, after the mailbox's `UIDVALIDITY` changes, or once they no longer match `IMAP_SEARCH` and match it again (for example after being read and marked unread). Test with a mailbox containing only mail you are comfortable forwarding. In dry-run continuous mode, the same messages will be classified repeatedly.

## Model performance settings

Almost all of the time per message is spent in the model, so these settings matter most:

- **Context size (`OLLAMA_NUM_CTX`, `EMAIL_MAX_CHARS`).** The prompt (instructions plus up to `EMAIL_MAX_CHARS` characters of email) must fit the model's context window, or Ollama drops text from the start, which is where the instructions are. The agent sets the context size explicitly (8192 tokens) and limits emails to 12,000 characters, about 3,000–4,000 tokens. At startup it warns if `EMAIL_MAX_CHARS` looks too large for `OLLAMA_NUM_CTX` (assuming ~3 characters per token), and per message if Ollama reports a prompt that nearly fills the context. A larger context uses more memory and makes long emails slower to process. Use the same `OLLAMA_NUM_CTX` in every client of the shared Ollama server: a model loaded with a different context size is reloaded.
- **Reply length (`OLLAMA_NUM_PREDICT`, `OLLAMA_JSON_SCHEMA`).** Generating tokens is the slowest step. The model is asked for a one-sentence reason, generation stops after 128 tokens, and a JSON schema constrains the output so malformed replies (and their retries) are rare. `spam_probability` is the first field, so if a reply is cut off at the limit the probability is still used (with a warning, and `[reason truncated]` as the reason).
- **Model loading (`OLLAMA_KEEP_ALIVE`, `OLLAMA_PRELOAD`).** Ollama unloads an idle model after its keep-alive time (30 minutes in `ollama-strix-halo`), and the next message then waits several seconds for it to load. The agent loads the model at startup, and `OLLAMA_KEEP_ALIVE=-1` keeps it loaded for as long as the agent sends requests; use that when the machine is dedicated to this agent. The keep-alive is set per request, so it applies to this agent's model only.

## Forwarded headers

The original message bytes are retained, with these headers prepended:

```text
X-Spam-Probability: 0.923400
X-Spam-Probability-Percent: 92.34%
X-Spam-Status: Yes
X-Spam-Classifier: ollama/llama3.1:8b
X-Spam-Reason: Brief model explanation
```

`X-Spam-Status` is `Yes` when the probability is at least `SPAM_THRESHOLD`; otherwise it is `No`. Mail clients can filter on these headers. Forwarding changes the message headers and the SMTP envelope sender, so existing DKIM signatures may no longer validate at the destination.

**Probability caveat:** the value is the local model's self-reported confidence, not a statistically calibrated probability. For production use, evaluate labeled mail from your environment, choose a threshold based on false-positive costs, and periodically review both destinations.

## Configuration reference

| Variable | Default | Purpose |
|---|---|---|
| `IMAP_HOST` | required | IMAP server |
| `IMAP_PORT` | `993` | IMAP port |
| `IMAP_USERNAME` | required | IMAP login |
| `IMAP_PASSWORD` | empty | IMAP password |
| `IMAP_MAILBOX` | `INBOX` | Source mailbox |
| `IMAP_USE_SSL` | `true` | Use implicit TLS |
| `IMAP_SEARCH` | `UNSEEN` | IMAP UID search expression |
| `IMAP_MARK_SEEN` | `true` | Mark seen after forwarding |
| `IMAP_TIMEOUT_SECONDS` | `60` | Socket timeout for every IMAP operation |
| `MAX_MESSAGE_ATTEMPTS` | `3` | Failed attempts before a message is skipped; `0` = retry forever |
| `SMTP_HOST` | required | SMTP server |
| `SMTP_PORT` | `587` | SMTP port |
| `SMTP_USERNAME` | empty | SMTP login; login skipped if empty |
| `SMTP_PASSWORD` | empty | SMTP password |
| `SMTP_FROM` | SMTP username | Envelope sender |
| `SMTP_USE_SSL` | `false` | Use implicit TLS, commonly port 465 |
| `SMTP_STARTTLS` | `true` | Upgrade plain SMTP with STARTTLS |
| `HAM_FORWARD_ADDRESS` | required | Destination for non-spam |
| `SPAM_FORWARD_ADDRESS` | required | Destination for spam |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Host URL for `ollama-strix-halo` |
| `OLLAMA_MODEL` | `llama3.1:8b` | Installed shared Ollama model |
| `SPAM_THRESHOLD` | `0.50` | Spam cutoff, from 0 to 1 |
| `POLL_SECONDS` | `60` | Delay between IMAP batches |
| `BATCH_SIZE` | `20` | Maximum messages per batch |
| `EMAIL_MAX_CHARS` | `12000` | Maximum text sent to the model; must fit `OLLAMA_NUM_CTX` |
| `LLM_TIMEOUT_SECONDS` | `120` | Ollama request timeout |
| `LLM_RETRIES` | `2` | Retries after the first model request |
| `OLLAMA_NUM_CTX` | `8192` | Model context size in tokens; `0` = Ollama's default |
| `OLLAMA_NUM_PREDICT` | `128` | Maximum tokens the model may generate per message |
| `OLLAMA_JSON_SCHEMA` | `true` | Constrain the reply with a JSON schema; `false` for Ollama older than 0.5 |
| `OLLAMA_KEEP_ALIVE` | empty | How long Ollama keeps the model loaded after a request (`30m`, `-1` = forever); empty = server default |
| `OLLAMA_PRELOAD` | `true` | Load the model at startup |
| `DRY_RUN` | `false` | Do not forward or mark seen |
| `LOG_LEVEL` | `INFO` | Python logging level |

| `TIMINGS` | `false` | Measure IMAP/SMTP/Ollama access times (same as `--timings`) |
| `TIMINGS_FILE` | empty | Append every timing sample to this JSONL file; turns timing on |
| `TIMINGS_REPORT_SECONDS` | `900` | Interval between logged timing summaries; `0` = only at exit |

Environment variables override values from `.env`. A different file can be supplied with `--env-file /path/to/file`.

## Timing measurements

With `--timings` (or `TIMINGS=true`) the agent times every access to an external service and logs aggregated statistics: every `TIMINGS_REPORT_SECONDS` (default 15 minutes; `--timings-interval` overrides it) and once more at exit (`--once`, Ctrl+C, `SIGTERM`).

```bash
python spam_filter_agent.py --once --dry-run --timings
python spam_filter_agent.py --timings --timings-file timings.jsonl --timings-interval 300
```

Example summary (durations shown in milliseconds):

```text
metric                  unit       n   err       mean     median      stdev        min        max        p95
imap.fetch                ms      20     0      41.20      38.75       9.13      29.02      66.40      60.11
ollama.request            ms      20     1    2210.47    2104.33     402.88    1650.12    3311.90    3015.62
ollama.output_rate     tok/s      20     0      38.90      39.02       0.71      37.10      40.05      39.80
smtp.forward              ms      20     0     112.30     108.90      15.02      90.44     160.37     140.05
...
(median and p95 over the last 10000 samples per metric; failed operations counted in err only)
```

| Metric | What is timed |
|---|---|
| `imap.connect` | TCP connect, TLS handshake, greeting |
| `imap.login`, `imap.select`, `imap.search` | one round trip each, once per batch |
| `imap.fetch` | `UID FETCH BODY.PEEK[]`, including transfer of the message |
| `imap.store` | `UID STORE +FLAGS (\Seen)` |
| `imap.logout` | `CLOSE` + `LOGOUT` |
| `ollama.request` | one HTTP request to `/api/chat` (each retry is a separate sample) |
| `ollama.classify` | whole classification: prompt extraction, all attempts and retry back-off |
| `ollama.preload` | the startup model load (`OLLAMA_PRELOAD`) |
| `ollama.server_total`, `ollama.load`, `ollama.prompt_eval`, `ollama.eval` | Ollama's own breakdown: total, model load, prompt processing, token generation |
| `ollama.prompt_tokens`, `ollama.output_tokens` | tokens per request (`tok`) |
| `ollama.prompt_rate`, `ollama.output_rate` | prompt-processing and generation speed (`tok/s`) |
| `smtp.connect` | TCP connect and greeting (plus TLS with `SMTP_USE_SSL`) |
| `smtp.starttls`, `smtp.login` | only when configured |
| `smtp.send` | `MAIL FROM`/`RCPT TO`/`DATA` up to the relay's acceptance |
| `smtp.forward` | whole forward: header construction, TLS context, all SMTP steps, `QUIT` |
| `message.total` | one message end to end: fetch, classify, forward, mark seen |
| `batch.total` | one poll: IMAP session plus all its messages |

Statistics per metric: `n` (successful samples), `err` (failed operations, including timeouts), `mean`, `median`, sample `stdev`, `min`, `max` and `p95`. Mean, stdev, min and max cover the whole run exactly; median and p95 use the most recent 10,000 samples so memory stays bounded. Failed operations are kept out of the statistics, so a 120 s timeout does not distort the mean of normal requests; look at `err` for those.

`ollama.request` minus `ollama.server_total` is the HTTP and queueing overhead. An `ollama.load` above a few milliseconds means the model had been unloaded (`OLLAMA_KEEP_ALIVE` expired, or another model displaced it); loads over a second are also logged. `ollama.prompt_eval` grows with the email length (`EMAIL_MAX_CHARS`); `ollama.eval` grows with the length of the model's reply.

`--timings-file` (or `TIMINGS_FILE`) appends one JSON line per sample, failures included, for offline analysis:

```json
{"ts": 1796399257.417, "metric": "imap.fetch", "value": 0.0412, "unit": "s", "ok": true, "uid": "11"}
```

Samples carry the IMAP UID and retry `attempt` where relevant, never message content. The file is appended to across runs. Timing is off by default; when off, it costs one attribute check per operation.

## Docker

The supplied Compose file joins the same external Docker network as `ollama-strix-halo` and overrides `OLLAMA_URL` to `http://ollama:11434`. Ollama does not need to listen on a LAN or host-gateway address.

Start Ollama first, then run this agent:

```bash
cd /spam-filter-agent
docker compose up -d --build
docker compose logs -f agent
```

The `.env` file is mounted read-only. If the Ollama project network is renamed, update `networks.ollama-shared.name` in `compose.yaml`. Host execution remains available with `python spam_filter_agent.py` and the default loopback Ollama URL.

## Tests

```bash
python -m unittest discover -s tests -v
```
