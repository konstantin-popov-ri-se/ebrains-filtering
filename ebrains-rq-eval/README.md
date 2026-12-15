# ebrains-rq-eval

Evaluation scripts for the research questions of the EBRAINS support agent. Reference material
(data format, data issues, RQ definitions) is in `../ebrains-agent-code-and-scripts`, which is not
changed from here.

Rules carried over from there: tickets (raw or pseudonymised) never leave the approved machine; the
scripts print aggregates only; prediction files hold refs and labels, no text, and stay with the data.

## RQ1: spam classification by local models (`spam_models.py`)

Runs a list of open models on the local `ollama-strix-halo` service over one or more
`tickets.jsonl` files and scores the answers against `labels.spam`: TP, FP, FN, TN, precision,
recall, false-alarm rate with its 95% upper bound, F1, AUC, latency, GPU share; an auto-close point
(threshold chosen on train, applied to test); and the RQ1 reference figures (header rules, 16 Oct)
recomputed on the same tickets, next to each model. JSONL only: no mail, no Zammad.

```bash
# on the Strix Halo host, with ollama-strix-halo up (make ps in ../ollama-strix-halo)
D=~/zammad-data                      # wherever the jsonl files are
uv run spam_models.py run $D/releases/v1/tickets.jsonl --models llama3.1:8b --n 20 --out $D/rq1/smoke.jsonl
uv run spam_models.py run $D/releases/v1/tickets.jsonl $D/out-api/tickets.jsonl --pull --out $D/rq1/preds.jsonl
uv run spam_models.py report $D/releases/v1/tickets.jsonl $D/out-api/tickets.jsonl \
    --preds $D/rq1/preds.jsonl --csv $D/rq1/rq1.csv --json $D/rq1/rq1.json
```

- Default models, small to large: llama3.2:3b, gemma3:4b, qwen3:4b, llama3.1:8b (the spam filter's
  model), qwen3:8b, gemma3:12b, gpt-oss:20b, mistral-small3.2:24b, gemma3:27b, qwen3:30b.
- The service holds one model at a time: a run evicts the spam filter's model and reloads
  `--restore-model` (llama3.1:8b) at the end. `num_ctx` is 8192, as in the spam-filter agents.
- Only tickets whose first customer message arrived with the ticket count (`--arrival-window`, 10 min);
  the others are counted as left out (e.g. records like `ex0.json` whose original mail was never captured).
- Stopping and rerunning continues where it stopped. `report` can be rerun any time.
- `uv run test_spam_models.py`: test on fictitious tickets with a fake Ollama.

### Evaluating the probabilities (`spam_report.py`)

`spam_models.py run` stores, per model and ticket, the yes/no answer and the unrounded
log-probabilities of the answers `true` and `false` at the answer position (`lp_true`, `lp_false`),
their difference, the **log-odds** (`log_odds`, the score), and P(spam) = 1 / (1 + exp(-log-odds)).
It requests the 20 most likely alternatives per output token (`--top-logprobs`); when `true` or
`false` is not among them, its log-probability is bounded by the lowest one returned (`bounded`).
Ranking uses the log-odds, which keep their resolution where P(spam) rounds to 0 or 1
(log-odds 38.5 is P(spam) = 1 - 2e-17).
Models spell the answer differently (`true`, ` true`, `True`, `"true`, or only `t`/`tr` when the word
is split); every alternative that begins the word `true` or `false` counts for it, and when the model
writes a space before the answer, the next position counts too, weighted by the space's probability.
Each prediction keeps the chosen token (`answer_token`) and all returned alternatives
(`alternatives`), so the score can be recomputed without asking the models again; the run log counts
the answer tokens per model. `spam_report.py` evaluates the scores and presents them. It reads
only the predictions file (refs, labels, probabilities): no tickets, no Ollama.

```bash
python3 spam_report.py $D/rq1/preds.jsonl --html $D/rq1/report.html --csv-dir $D/rq1/csv
```

The models are not trained, so ranking, distributions and checks use all tickets. Only the two
triage thresholds are fitted: set on `--fit` (train) and checked on `--check` (test). Only
predictions of the current score version (`--score-version`, `logodds-v2`) count.

- triage: per model two thresholds on the log-odds, set on train. Above the first is **certain
  spam** (above every legitimate train ticket), below the second **certain legitimate** (below
  every spam train ticket), the rest goes to **human review**. Applied to test: how many tickets
  land in each group, and the errors there (legitimate tickets in "certain spam", spam in "certain
  legitimate") with their rates and one-sided 95% upper bounds. Also the ref of the ticket that
  sets each threshold (check its label), and for comparison the thresholds set on all tickets.
  `--allow k` allows k errors on each side on train;
- check of P(true) + P(false): exactly 1, close to 1, or low (with the most frequent other tokens),
  and whether the stored scores agree with each other;
- ranking: AUC (the probability that a random spam ticket scores higher than a random legitimate
  one, ties counted half; equal to the area under the ROC curve), 95% interval and paired test
  against `--reference` (DeLong), average precision;
- probability quality: Brier score, log loss, calibration error;
- log-odds distribution per class, and the model's own answer (TP/FP/FN/TN);
- `--html`: one page with the tables and charts (triage, AUC, distributions with the thresholds,
  ROC and precision-recall curves, calibration), light and dark. `python3 test_spam_report.py`
  tests it on synthetic predictions.

### Checking the labels (`label_check.py`)

Lists tickets whose spam label is probably wrong, from the models' combined judgement, for checking
by hand; it changes nothing. Each model's log-odds are calibrated (Platt scaling, cross-fitted over
5 groups of tickets) and averaged with weight AUC - 0.5; the mean is calibrated once more. Two lists,
sorted by the estimated probability that the label is wrong: labelled spam but probably legitimate,
and labelled legitimate but probably spam. Refs, splits and numbers only.

```bash
python3 label_check.py $D/rq1/preds2.jsonl --out-dir $D/rq1/label-check
```

The estimates learn from the labels they question, so the order is the reliable part; the number of
tickets above 0.5 is the better count of likely wrong labels. `python3 test_label_check.py` tests it
with planted wrong labels.

### Reviewing the flagged labels (`label_review.py`, `label_revise.py`, `label_update_tickets.py`)

Three tools around one append-only decisions log (format in `review_common.py`). The review tools
show ticket text, so run them on the data machine only; none of them sends anything anywhere.

```bash
python3 label_review.py  $T --suspects $D/rq1/label-check --list spam --decisions $D/rq1/review.decisions.jsonl
python3 label_review.py  $T --suspects $D/rq1/label-check --list legit --decisions $D/rq1/review.decisions.jsonl
python3 label_revise.py  $T --decisions $D/rq1/review.decisions.jsonl --history
python3 label_revise.py  $T --decisions $D/rq1/review.decisions.jsonl --list spam --only changed --suspects $D/rq1/label-check
python3 label_update_tickets.py $T --decisions $D/rq1/review.decisions.jsonl --out $D/rq1/tickets-reviewed.jsonl
```

(`$T` = the tickets.jsonl the label check was made on.)

- `label_review.py` goes over the undecided flagged tickets of one list (`spam`: labelled spam,
  probably legitimate; `legit`: the reverse), most suspicious first. Keys: `s` spam, `l` legitimate,
  Enter next, `a` annotate, `u` undo the decision, `b` back, `f` full text, `q` quit.
- `label_revise.py` goes over decisions already made (same keys), or prints the log (`--history`).
- `label_update_tickets.py` writes the new tickets file: same tickets, same structure, only
  `labels.spam` changed where a decision says so, no annotations; unchanged lines are copied byte for
  byte. Its manifest (`--out` + `.manifest.json`) records the input, log and output with their
  SHA-256 and lists each changed ticket.
- The log is bound to its tickets file by SHA-256: every tool stops on another file (unless
  `--allow-changed-input`, which is logged). Problems the checksum can't catch are reported, and such
  decisions are not applied. Every record carries its UTC time; nothing in the log is ever changed.
- Grouping several tickets into one decision is not offered yet; the review loop works on units of
  one ticket, so a grouping rule can be added in `make_units()` without changing the log or the tools.

`python3 test_label_review.py` tests all three on fictitious tickets.

### Rerunning the report on reviewed labels (`preds_relabel.py`)

```bash
python3 preds_relabel.py $T $D/rq1/tickets-reviewed.jsonl $D/rq1/preds2.jsonl --out $D/rq1/preds2-reviewed.jsonl
python3 spam_report.py $D/rq1/preds2-reviewed.jsonl
```

Takes the label difference between the original and reviewed tickets files (checked against the
reviewed file's manifest by SHA-256) and writes a copy of the predictions with `expected_spam`
following the reviewed labels; nothing else changes and no model is rerun. Rows already relabelled,
and rows from other data, are counted and left alone. `python3 test_preds_relabel.py` tests it.

Rerunning one model (e.g. gpt-oss:20b, whose answers were cut off at 64 output tokens): answers cut
off are now retried once with 1,024 tokens, and `--redo` classifies tickets already done again; the
report uses the latest prediction per ticket.

```bash
python3 spam_models.py run $D/releases/v1/tickets.jsonl --models gpt-oss:20b --redo --out $D/rq1/preds.jsonl
```

## Drafts not yet adapted (`eval/`, `env/`)

Earlier drafts for RQ1–RQ3 moved out of the reference repository. They still import helpers from
there and don't run from this folder yet; `README-rq-section.patch` is the README text that went with them.
