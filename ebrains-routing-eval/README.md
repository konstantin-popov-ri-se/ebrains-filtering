# ebrains-routing-eval

How well do local models on Ollama route legitimate EBRAINS helpdesk tickets to the right
support group, given the frontline manual's group descriptions? A sibling of `../ebrains-rq-eval`
(RQ1, spam), built the same way. The data format and data issues are described in
`../ebrains-agent-code-and-scripts`, which is reference only.

Rules carried over: tickets (raw or pseudonymised) never leave the approved machine; ticket text
goes only to the local Ollama service; the scripts print aggregates only; prediction files hold
refs, labels and probabilities, no text, and stay with the data. The groups file comes from the
internal manual and stays outside git (`private/` is git-ignored).

## 1. Route the tickets (`group_models.py`)

```bash
# on the Strix Halo host, with ollama-strix-halo up (make ps in ../ollama-strix-halo)
D=~/zammad-data
G=private/groups-triage-v2.txt         # or wherever the groups file is kept
uv run group_models.py $D/releases/v1/tickets.jsonl --groups-file $G --dry-run          # counts only
uv run group_models.py $D/releases/v1/tickets.jsonl --groups-file $G --models qwen3:4b --n 20 --out $D/routing/smoke.jsonl
uv run group_models.py $D/releases/v1/tickets.jsonl --groups-file $G --pull --out $D/routing/preds.jsonl
```

- **Tickets:** every legitimate ticket (`labels.spam` false) whose label is final (closed or
  merged), with a destination group and a first customer message that arrived with the ticket
  (as in RQ1, `--arrival-window` 10 min). There's no cap per form template. Run `--dry-run` first
  to see the counts per group and what was left out.
- **Groups offered:** everything in the groups file, plus every destination found in the data
  (those without a description are offered by name only). Names are matched case-insensitively
  against the data. With the 12 Nov file, `Other inquiries` will be taken as the data's spelling,
  if that is `Other Inquiries`. `--only-described` offers only the file's groups.
- **Prompt (`route-v1`):** the group list with descriptions, then the subject and first customer
  message. The answer is `{"group": ...}`, restricted by a JSON-schema enum. Temperature 0, seed 1,
  `num_ctx` 8192, thinking off where the model allows it.
- **Probabilities:** from the token log-probabilities along the group name. This gives the model's
  probability for its own answer (`p_chosen`, its confidence) and for the alternatives, including
  the runner-up. Partial alternatives that several groups share are not attributed (`p_mass` < 1).
- **Default models:** the same ten as RQ1, from llama3.2:3b to qwen3:30b. The run evicts the spam
  filter's model and reloads `--restore-model` (llama3.1:8b) at the end.
- **Resuming:** a stopped run continues where it stopped. A changed groups file or `--only-described`
  starts a separate series in the same file. `--redo` routes the tickets again.

## 2. Compare the models (`group_report.py`)

```bash
python3 group_report.py $D/routing/preds.jsonl --html $D/routing/report.html --md $D/routing/summary.md \
    --csv-dir $D/routing/csv --json $D/routing/results.json
```

This reads only the predictions file: no tickets, no Ollama. All models are compared on the same
tickets (the ones every model routed).

- **Accuracy:** with a 95% Wilson interval, against a majority baseline, plus an exact McNemar test
  against the best model.
- **Macro recall and F1:** every group with ≥ `--min-group` tickets weighs the same, because the
  "validate an institution" form would otherwise dominate.
- **Forms and free text:** accuracy on form templates (subject seen ≥ `--template-min` times,
  matched by subject hash) and on free text, reported separately.
- **Group role:** accuracy for topic groups vs. Routing (frontline), Operations (fallback),
  Security and CERT (parking) and the unowned groups. A label in a non-topic group says who handled
  the ticket, not necessarily where it belongs (README-data-issues.md). `--roles FILE` overrides
  the mapping.
- **Answer details:** top-2 accuracy, legitimate tickets sent to Spam, and invalid answers.
- **Confidence:** AUC for telling right from wrong answers, calibration error, and an
  **auto-route** operating point. That is the confidence threshold that reaches `--target` (95%)
  accuracy on train, applied to test: the share that could be routed without a person, and how
  accurate it is.
- **Per group:** recall and precision, the most frequent confusions, and a confusion matrix per
  model (CSV).
- **Outputs:** `--md` writes a readable summary with automatic findings, the starting point for
  the findings document. `--html` writes one page with charts and tables, in light and dark.

## Tests

`python3 test_group_models.py` runs both scripts on fictitious tickets with a fake Ollama (no
real data, no real model) and writes the sample page to `out/test-report.html`.
