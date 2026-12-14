# Routing EBRAINS tickets with local models: findings

13 Dec 2026 · run `route-v1`, groups file `bf1565292cee` (draft of 12 Nov), all groups offered ·
source: `group_report.py --md` summary (aggregates only)

## In short

- **Specialist tickets are routed well; the frontline labels are not reproduced.** The best models
  route 82–83% of tickets for the specialist teams correctly (atlases, neuromorphic computing,
  medical data, Collaboratory, …). Every model reproduces only 0–44% of the tickets labelled Routing
  or Operations.
- **The overall ranking mostly measures the Routing/Operations labels, not the routing quality.**
  gemma3:12b is first overall (71.5%) largely because it keeps more tickets in Routing. On the
  specialist groups it is only sixth (73%). There, gemma3:27b (83%) and mistral-small3.2:24b (82%)
  lead.
- **No model is ready to route without a person.** No model reached the 95% target on the test
  tickets: the best got 84–88% right on about half of them. The models' confidence is coarse and
  overconfident.
- **Shortlist:** mistral-small3.2:24b and gemma3:12b, with qwen3:8b as the fast option. Drop
  llama3.2:3b and llama3.1:8b.

## What was tested

Ten local models on the Strix Halo Ollama service, from llama3.2:3b to qwen3:30b. Each routed the
same 592 legitimate, closed tickets, given the group list with the manual's descriptions: about 480
training tickets and 108 test tickets. Each model saw the subject and the first customer message and
had to pick one group. The correct answer is the group the ticket ended up in (`labels.destination`).
The models aren't trained on the data, so all tickets count. The train/test split matters only for
the auto-routing threshold.

Three things to know about the tickets:

- **Half of them are one group.** 299 of the 592 (50.5%) are Access to EBRAINS, so sending
  everything there already scores 50.5%.
- **Most of them are forms.** 489 tickets (83%) share their subject with at least 9 others (form
  templates, mainly "Request to validate an institution").
- **Several groups have very few tickets.** Knowledge Graph, HPC and Tech Coordination have 1–2
  tickets each. Simulation, Education Program, Security and CERT and Other inquiries have none.

## 1. Overall accuracy

| model | accuracy | 95% CI | macro recall | top-2 | s/ticket |
|---|---:|---:|---:|---:|---:|
| gemma3:12b | 71.5% | 68–75% | 58.9% | 84.5% | 1.27 |
| mistral-small3.2:24b | 68.8% | 65–72% | 65.3% | 76.0% | 1.39 |
| qwen3:8b | 68.6% | 65–72% | 55.3% | 85.6% | 0.53 |
| gpt-oss:20b | 67.4% | 64–71% | 58.4% | 72.8% | 1.09 |
| gemma3:27b | 67.1% | 63–71% | 60.3% | 82.1% | 2.55 |
| qwen3:4b | 64.7% | 61–68% | 55.7% | 78.5% | 0.37 |
| qwen3:30b | 64.7% | 61–68% | 56.7% | 71.5% | 0.36 |
| llama3.1:8b | 63.0% | 59–67% | 47.8% | 73.1% | 0.49 |
| gemma3:4b | 62.0% | 58–66% | 49.0% | 67.9% | 0.51 |
| llama3.2:3b | 57.8% | 54–62% | 33.1% | 61.5% | 0.26 |

All models beat the 50.5% majority baseline. The top three are close. The test against gemma3:12b
on the same tickets gives p = 0.057 for qwen3:8b and p = 0.044 for mistral-small3.2:24b (McNemar).
With nine comparisons, a fair cut-off is about 0.006, so neither is clearly worse than gemma3:12b.
"Top-2" counts a ticket as right when the labelled group is the model's first or second choice.
gemma3:12b and qwen3:8b reach about 85% that way.

## 2. Why the overall ranking misleads

Almost every model is right on almost every Access to EBRAINS ticket (98–100%). The differences
come from the 196 tickets labelled **Routing** (144) or **Operations** (52):

| model | Routing | Operations | specialist groups¹ |
|---|---:|---:|---:|
| gemma3:12b | 32% | 31% | 73% |
| qwen3:8b | 20% | 44% | 67% |
| mistral-small3.2:24b | 12% | 33% | 82% |
| gemma3:27b | 10% | 23% | 83% |
| llama3.2:3b | 1% | 15% | 37% |

¹ The 82 tickets of the topic groups other than Access to EBRAINS. Reconstructed from the rounded
per-group recall, so each count may be off by ±1 ticket.

For every model, the most frequent error is **Routing → Access to EBRAINS** (56–96 tickets),
followed by **Operations → Access to EBRAINS** (11–29). The counts suggest these are mostly form
tickets:
- There are 489 form tickets but only 299 Access tickets, so about 190 forms carry another label.
- Routing and Operations together hold 196 tickets.
- The 103 free-text tickets roughly match the 97 tickets of the specialist groups.

If so, these are validation requests the frontline handled itself, so their label stayed Routing.
The groups file, however, says such forms belong to Access to EBRAINS. A model that follows the
description is then marked wrong. The label says who handled the ticket, not what it is about (as
README-data-issues.md already warns). This is an inference from the counts; a check on the host is
listed below.

Consequences:
- A model ranks high overall when it keeps forms in Routing, which goes against the description it
  was given.
- The ranking on the specialist groups, where the labels can be trusted most, is different:

| model | specialist groups (82) | 95% CI | + Share data (97) |
|---|---:|---:|---:|
| gemma3:27b | 83% | 73–90% | 79% |
| mistral-small3.2:24b | 82% | 72–89% | 78% |
| qwen3:4b | 76% | 65–84% | 70% |
| qwen3:30b | 76% | 65–84% | 71% |
| gpt-oss:20b | 74% | 64–83% | 70% |
| gemma3:12b | 73% | 63–82% | 67% |
| gemma3:4b | 72% | 61–81% | 66% |
| qwen3:8b | 67% | 56–76% | 64% |
| llama3.1:8b | 66% | 55–75% | 61% |
| llama3.2:3b | 37% | 27–47% | 36% |

The intervals are wide (82 tickets), and these differences have not been tested on paired tickets
yet.

## 3. Groups and descriptions

- **Clearly separable:**
  - Brain atlases: 63–93% of its tickets routed correctly.
  - Neuromorphic computing: 71–96%, except llama3.2:3b at 18%.
  - Medical and Sensitive Data Services: 50–75%.
- **Weak:**
  - EBRAINS Collaboratory: 14–71%, 7 tickets.
  - Share data, models and software: 33–60%. gemma3:12b sends 7 of its tickets to Knowledge Graph,
    so the two descriptions overlap.
- **Groups with no tickets attract errors:**
  - Other inquiries ("effectively a frontline group") takes 8–50 Routing tickets, depending on the
    model.
  - Tech Coordination takes 8 Operations tickets from gemma3:4b.
- **If Routing and Other inquiries both counted as frontline,** qwen3:8b would tie gemma3:12b
  overall (72.8%), and the smaller qwen and gemma models would gain 4–8 points. This uses the five
  most frequent errors per model, so it's a lower bound; it's not shown for mistral-small3.2:24b,
  whose top five errors don't include this one.
- **Too few tickets to judge:** Knowledge Graph, High-performance computing (2 each) and Tech
  Coordination (1).

## 4. Legitimate tickets sent to Spam

- mistral-small3.2:24b and gpt-oss:20b each send 12 legitimate tickets to Spam, gemma3:27b 10, and
  the others 0–6.
- They are nearly all Routing tickets. The frontline closes junk mail without the spam tag, so some
  of them may be such mail. By the agreed rule (ground truth = the spam tag), they still count as
  errors.
- Of the shortlisted models, gemma3:12b and qwen3:8b send 6 each.

## 5. Confidence and auto-routing

For every answer, the run records how likely the model thought it was. "Auto-routing" sets a
threshold on the training tickets so that the answers above it are 95% right, then checks it on the
108 test tickets:

| model | right vs wrong (AUC) | test tickets auto-routed | of those right | 95% CI |
|---|---:|---:|---:|---:|
| qwen3:8b | 0.82 | 55% | 88% | 77–94% |
| qwen3:30b | 0.90 | 55% | 88% | 77–94% |
| qwen3:4b | 0.89 | 54% | 88% | 77–94% |
| mistral-small3.2:24b | 0.85 | 56% | 84% | 72–91% |
| gemma3:12b | 0.71 | 2% | 50% | 9–91% |
| gemma3:27b, gemma3:4b | 0.80, 0.86 | 0% | – | – |
| gpt-oss:20b | 0.46 | 0% | – | – |

- **No model holds 95% on the test tickets.** The best reach 84–88% on about half of them. The
  calibration error is 24–36 points: the models are much more confident than they are right.
- **The thresholds sit at 0.998–1.000.** The confidence barely varies, so it's a coarse signal.
- **The gemma3 models give almost no usable threshold.**
- **gpt-oss:20b's confidence is useless** (AUC below 0.5). It can't turn off its reasoning, so the
  recorded probabilities probably don't reflect its decision.
- The 95% target is partly out of reach because of the Routing labels: a confident, correct-looking
  "Access to EBRAINS" counts as wrong when the label is Routing.

## 6. Speed

- **Fast:** qwen3:30b (0.36 s per ticket, MoE) and qwen3:8b (0.53 s). qwen3:8b is statistically
  tied with the best model overall and has the best top-2 accuracy.
- **Slow without gain:** gemma3:27b is the slowest (2.55 s) and isn't better overall than
  gemma3:12b (1.27 s). It is among the best on specialist groups, though, about as good as
  mistral-small3.2:24b at 1.39 s.
- **Fastest:** llama3.2:3b (0.26 s), but it is clearly the weakest everywhere.

## Recommendation

There's no single winner until decision D3 (how to score the Routing and Operations labels) is
made. For now:

- **mistral-small3.2:24b:** best on specialist groups among the faster large models, best macro
  recall. Watch its 12 tickets sent to Spam.
- **gemma3:12b:** best overall, and the best of the shortlist on Routing tickets.
- **qwen3:8b:** the fast option, tied for best overall, best top-2. Weaker on the specialist groups.
- **Drop** llama3.2:3b and llama3.1:8b. **Don't use** gpt-oss:20b where confidence matters.

Use the models to suggest one or two groups to a person, not to route unattended.

## Next steps

1. **Check the form hypothesis on the host.** Cross-tabulate template vs. labelled group. If the
   Routing and Operations errors are institution forms, report those tickets separately (D3).
2. **Add the specialist-group score to `group_report.py`,** with the paired test, so the second
   ranking above comes from the data rather than from rounded percentages.
3. **Optionally merge the frontline groups when scoring** (Routing + Other inquiries) and see how
   the ranking moves.
4. **Sharpen the descriptions** of Share data vs. Knowledge Graph and Other inquiries vs. Routing,
   and rerun the shortlist only. A changed groups file starts a new series automatically.

## Limitations

- The correct answer is the final group, which reflects who handled the ticket. It is not an
  independent judgement of where the ticket belongs.
- The test split is small: 108 tickets.
- Several groups have 0–2 tickets, so the results say nothing about them.
- Only one prompt and one groups file were tested, without examples, and with thinking off where
  the model allows it.
