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

Rerunning one model (e.g. gpt-oss:20b, whose answers were cut off at 64 output tokens): answers cut
off are now retried once with 1,024 tokens, and `--redo` classifies tickets already done again; the
report uses the latest prediction per ticket.

```bash
python3 spam_models.py run $D/releases/v1/tickets.jsonl --models gpt-oss:20b --redo --out $D/rq1/preds.jsonl
```

## Drafts not yet adapted (`eval/`, `env/`)

Earlier drafts for RQ1–RQ3 moved out of the reference repository. They still import helpers from
there and don't run from this folder yet; `README-rq-section.patch` is the README text that went with them.
