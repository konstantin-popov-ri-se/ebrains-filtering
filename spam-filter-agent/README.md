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

Messages that fail classification or forwarding are left unseen for a later retry. Test with a mailbox containing only mail you are comfortable forwarding. In dry-run continuous mode, the same messages will be classified repeatedly.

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
| `EMAIL_MAX_CHARS` | `24000` | Maximum text sent to the model |
| `LLM_TIMEOUT_SECONDS` | `120` | Ollama request timeout |
| `LLM_RETRIES` | `2` | Retries after the first model request |
| `DRY_RUN` | `false` | Do not forward or mark seen |
| `LOG_LEVEL` | `INFO` | Python logging level |

Environment variables override values from `.env`. A different file can be supplied with `--env-file /path/to/file`.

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
