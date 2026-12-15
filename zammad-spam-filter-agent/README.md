# Zammad spam-filtering agent

Poll a Zammad intake group, classify tickets with a local Ollama model, route them into separate processing and spam groups, and permanently delete expired spam tickets.

## Workflow

Each pass pages through `GET /api/v1/tickets`, which returns only tickets the API token's user is permitted to read, and keeps the tickets of the group it needs. Zammad's group permissions therefore scope what the agent sees; ticket search and Elasticsearch are not used.

For each ticket in the configured intake group, the agent:

1. Reads the ticket title and public article bodies through Zammad's REST API.
2. Excludes internal notes, attachments, and external resources from model input.
3. Requests a JSON spam probability and short reason from Ollama.
4. Adds an **internal note** containing probability, percentage, decision, model, and reason.
5. Moves the ticket to either the processing group or the spam group.
6. Leaves tickets in the intake group when classification or routing fails so later polls can retry them.

A separate cleanup pass finds tickets in the spam group whose `updated_at` timestamp is older than the configured retention period. The agent rereads each candidate and confirms it is still in the spam group before deleting it.

**Retention is measured from the last ticket update.** Moving a ticket into spam updates its timestamp, so retention effectively starts at classification. A later operator edit or note postpones deletion. This avoids maintaining a separate state database.

> **Warning:** Zammad ticket deletion is permanent. Test with `DRY_RUN=true`, begin with a long retention period, and ensure the Zammad server has appropriate backups.

## Requirements

- Python 3.11+ for host execution, or Docker with Compose v2.
- Zammad with its `/api/v1` REST API reachable by the agent.
- Three existing, active, distinct Zammad groups.
- A Zammad API token with permissions to:
  - list groups;
  - read tickets and articles in the intake and spam groups only;
  - update ticket groups;
  - create internal notes;
  - delete tickets if automatic cleanup is enabled.
- The **`/ollama-strix-halo`** Ollama service with the selected model downloaded.

The agent uses only Python's standard library.

## 1. Prepare Zammad

Create these groups in Zammad, or choose your own names:

| Purpose | Default name |
|---|---|
| Unclassified incoming requests | `Incoming` |
| Legitimate requests awaiting human processing | `Support` |
| Requests classified as spam | `Spam` |

Configure mail channels or other ticket creation flows to place unclassified requests in `Incoming`. Do not use that same group as a destination.

Create a dedicated service-account user with the `ticket.agent` permission and no admin permissions, then create its API token (Profile → Token Access). Its **group permissions** decide which tickets the agent can see:

| Group | Access | Why |
|---|---|---|
| `Incoming` | `full` (or `read` + `change`) | Read tickets, add the note, move them out |
| `Spam` | `full` (or `read` + `change`, plus delete rights) | Find and delete expired spam |
| `Support` | the least access Zammad accepts for moving a ticket in; try `create` | Destination only; the agent never reads it |
| any other group | none | Keeps every scan short and the agent out of unrelated tickets |

Because `/tickets` has no group filter, the agent pages through **every** ticket the token can read and discards other groups. If the token can read `Support` or other groups, their tickets, including closed ones, are paged through on every poll, and `ZAMMAD_MAX_SCAN_PAGES` may be reached before new intake tickets are seen. The agent logs a one-time warning for each visible group outside `Incoming`/`Spam`, and another warning whenever the page cap is hit.

Check in staging that a move into `Support` succeeds with the access you grant there. If Zammad rejects it, raise that group's access and size `ZAMMAD_MAX_SCAN_PAGES` for the extra tickets.

If deletion is not permitted, set `ZAMMAD_DELETE_SPAM=false` and use the spam group for manual review instead.

Keep the spam group exclusively for disposable tickets. Any ticket left there long enough is eligible for permanent deletion.

## 2. Start shared Ollama

Start the ROCm-enabled service created in the companion project:

```bash
cd /ollama-strix-halo
cp .env.example .env        # if not already configured
make up
make pull MODEL=llama3.1:8b
make test MODEL=llama3.1:8b
```

For the Ryzen AI MAX+ 395 target, `ollama ps` should report GPU offload. This agent uses Ollama over HTTP and works identically with CPU-only Ollama, though inference will be slower.

## 3. Configure this agent

```bash
cd /zammad-spam-filter-agent
cp .env.example .env
chmod 600 .env
```

Edit at least:

```dotenv
ZAMMAD_URL=https://zammad.example.com
ZAMMAD_TOKEN=your-restricted-token
ZAMMAD_INTAKE_GROUP=Incoming
ZAMMAD_HAM_GROUP=Support
ZAMMAD_SPAM_GROUP=Spam
ZAMMAD_SPAM_RETENTION_SECONDS=604800
OLLAMA_MODEL=llama3.1:8b
```

The default retention is **604800 seconds (seven days)**. Do not append `/api/v1` to `ZAMMAD_URL`; the client adds that path itself.

### Run safely on the host

Host execution connects to the Ollama container through its loopback-published port:

```bash
python3 zammad_spam_filter_agent.py --once --dry-run
```

Inspect logs carefully. Dry-run mode performs Zammad reads and Ollama classification but does not move tickets, create notes, or delete tickets.

Run one real pass:

```bash
python3 zammad_spam_filter_agent.py --once
```

Run continuously:

```bash
python3 zammad_spam_filter_agent.py
```

## 4. Run with Docker beside Ollama

The supplied Compose file joins the external network **`ollama-strix-halo_default`** and overrides `OLLAMA_URL` to `http://ollama:11434`. Container-to-container traffic therefore does not require exposing Ollama on a LAN address.

Start Ollama first, then:

```bash
cd /zammad-spam-filter-agent
docker compose up -d --build
docker compose logs -f agent
```

The `.env` file is mounted read-only. The service runs as an unprivileged user. No writable volume is needed because retention uses Zammad timestamps.

If the Ollama Compose project name or network is changed, update `networks.ollama-shared.name` in this project's `compose.yaml`.

## Internal classification note

A routed ticket receives a note similar to:

```text
Automated spam classification
Spam probability: 0.923400 (92.34%)
Classification: spam
Model: llama3.1:8b
Reason: Unsolicited offer with suspicious payment request
```

The note is internal, so it is not sent as a public customer reply. Zammad retains it in ticket history for audit and review.

The probability is the model's **self-reported confidence**, not a calibrated statistical probability. Evaluate representative tickets, monitor false positives, and adjust `SPAM_THRESHOLD` conservatively.

## Configuration reference

| Variable | Default | Purpose |
|---|---|---|
| `ZAMMAD_URL` | required | Zammad base URL, without `/api/v1` |
| `ZAMMAD_TOKEN` | required | API token |
| `ZAMMAD_VERIFY_TLS` | `true` | Verify Zammad TLS certificate/hostname |
| `ZAMMAD_CA_FILE` | empty | Optional PEM CA bundle for private PKI |
| `ZAMMAD_INTAKE_GROUP` | `Incoming` | Group polled for unclassified tickets |
| `ZAMMAD_HAM_GROUP` | `Support` | Destination for non-spam |
| `ZAMMAD_SPAM_GROUP` | `Spam` | Destination for spam |
| `ZAMMAD_SPAM_RETENTION_SECONDS` | `604800` | Age from `updated_at` before deletion |
| `ZAMMAD_DELETE_SPAM` | `true` | Enable permanent spam cleanup |
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama base URL for host execution |
| `OLLAMA_MODEL` | `llama3.1:8b` | Installed Ollama model |
| `SPAM_THRESHOLD` | `0.50` | Probability at which a ticket is spam |
| `POLL_SECONDS` | `60` | Delay between sequential polling passes |
| `BATCH_SIZE` | `20` | Maximum intake and spam tickets handled per pass |
| `ZAMMAD_MAX_SCAN_PAGES` | `50` | Maximum `/tickets` pages (100 tickets each) read per group scan |
| `TICKET_MAX_CHARS` | `24000` | Maximum ticket text sent to Ollama |
| `HTTP_TIMEOUT_SECONDS` | `120` | Zammad and Ollama request timeout |
| `LLM_RETRIES` | `2` | Ollama retries after the first attempt |
| `DRY_RUN` | `false` | Disable notes, group moves, and deletion |
| `LOG_LEVEL` | `INFO` | Python logging level |

Environment variables override `.env` values. Use `--env-file /path/to/file` for an alternative configuration file.

## Operational behavior and limitations

- Polling and model calls are sequential; no ticket is processed concurrently within one agent process.
- Run only one active writer for the intake workflow to avoid competing routing decisions.
- Each scan stops once `BATCH_SIZE` matching tickets are found; remaining tickets are handled in later passes.
- Scan cost grows with the number of tickets the token can read, not only with intake or spam volume. Keep its group access narrow.
- Malformed model responses and API failures leave intake tickets available for retry.
- A ticket may be changed by another user between the scan and the update. Exclusive workflow ownership is recommended.
- Cleanup confirms current group and timestamp immediately before deletion, but this is not a distributed transaction.
- Disabling `ZAMMAD_DELETE_SPAM` leaves all spam tickets for manual review.
- With `DRY_RUN=true`, the same tickets and deletion candidates appear repeatedly because no state changes occur.
- `--once` returns after one intake and cleanup attempt; individual failures are logged but do not currently produce a nonzero exit status.
- Only public text is classified. Attachments, sender reputation, URLs, and images are not analyzed.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

Tests cover model-response validation, public/internal article selection, HTML cleanup, fail-closed retention decisions, and permission-scoped group scanning (pagination, filtering, warnings). They do not replace staging tests against your actual Zammad permissions and version.
