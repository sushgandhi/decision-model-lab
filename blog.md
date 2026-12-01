# Before the Agent: The Decision Contract Matters More Than the Model Menu

*A checkpoint from comparing Venn, Jev, Microsoft Decision-1.1, GPT and classical
baselines. Results snapshot: December 1, 2026.*

We started with a practical question: when should we train a small local decision
model, and when should we call a hosted decision API?

We wanted something runnable on a DGX Spark, reusable with a future private
dataset, and able to call Azure-hosted models when needed. We tested complaint
routing, then a bounded root-cause diagnosis task.

The most useful outcome was not a winning model. It was learning how much the
comparison depended on the **decision contract**:

> What must be decided, from which evidence, available at what time, and what
> counts as a correct decision?

That sounds like benchmark housekeeping. In our experiments, it was central to
interpreting the results.

## What this adds to `llm-decisions`

[Karol Zak's `llm-decisions`](https://github.com/karolzak/llm-decisions) is important
related work, not a straw man. Its benchmark already compares hosted decisions,
general-purpose models and embedding baselines. It goes much further than our
work on controlled readouts, calibration, selective prediction, probing
Decision-1, and training open-model replicas.

So "a trained classifier can compete with a decision API" is **not** our novel
claim. Neither is "different tasks favor different approaches."

Our contribution is a complementary engineering case study:

| Question | Existing related work | Our emphasis |
|---|---|---|
| How is a decision extracted? | Controlled readout experiments and API probes | We treat the hosted services as black boxes |
| Which tasks? | Contract compliance and intent routing, plus further replication evaluations | Complaint routing followed by telemetry-based component-and-fault diagnosis |
| What changes at evaluation? | Dataset-specific frozen evaluation protocols | An entirely held-out microservice system, with many more candidates per incident |
| What can a headline metric hide? | Calibration and selective-prediction analysis | Candidate-level accuracy versus complete incident-level success |
| What must an operator build? | Reproducible benchmark and training infrastructure | A local Venn pipeline, evidence preparation, resumable API journals and retained audit artifacts |

This is not an extension of that repository's code or a reproduction of its
results. The datasets, models, versions and protocols differ; scores should not
be pooled into one leaderboard. Its internal-mechanism findings are the author's
findings, not something we independently verified.

The distinction is simple: **that project investigates decision mechanisms in
depth; this post investigates what happens when we turn operational telemetry
into a decision task.**

## 1. Begin with a task where the inputs are already language

Our first task was routing consumer complaints into four product categories.
We prepared 800 training examples, 200 calibration examples and 400 test examples
from the official CFPB narrative archive.

For this experiment, Venn meant a frozen embedding reader followed by a freshly
trained linear classification head. We did not fine-tune the reader.

| Pipeline | Correct / 400 | Accuracy |
|---|---:|---:|
| TF-IDF + logistic regression | 353 | 88.25% |
| Frozen reader + trained Venn head | 350 | 87.50% |
| Jev, zero-shot | 366 | 91.50% |
| Jev + three retrieved training examples | 371 | 92.75% |

The retrieval condition supplied labeled training examples in the request. It
did not update Jev's weights.

The lesson was modest but useful: the local trained embedding classifier did
not beat a strong lexical baseline in this run. Hosted decisions performed
better on the observed test set, with different deployment and adaptation costs.

This alone would largely echo existing classification benchmarks. The more
interesting lesson came when the input stopped being naturally linguistic.

## 2. A small output schema can conceal a difficult diagnosis

For the second task, we used all 270 incidents in the audited RCAEval RE2 suite:

- **120 training incidents:** Online Boutique and Sock Shop, repetitions 1-2.
- **60 calibration incidents:** those systems, repetition 3.
- **90 test incidents:** Train Ticket, an entirely held-out system.

Each incident had a single injected fault. A correct answer required both the
root-cause component and its fault family: CPU, memory, disk I/O, network delay,
packet loss or socket exhaustion.

We converted metrics and traces into fixed, label-blind summaries. Each candidate
component had 55 numeric features: channel shifts, ratios, tail shifts,
availability flags and shared context. Raw component names were replaced with
opaque IDs.

Trees consumed those numbers directly. Venn consumed JSON text describing the
same numeric features through its embedding reader. Hosted models received the
incident's prepared evidence.

We controlled the underlying facts, **not the inductive bias**. Numeric features
and text embeddings are not interchangeable representations merely because
they describe the same incident.

| Pipeline | Correct component | Correct fault | Both correct |
|---|---:|---:|---:|
| Trained Venn candidate head | 45/90 | 17/90 | 5/90 |
| Numeric features + boosted trees | 68/90 | 52/90 | 43/90 |
| Jev | 71/90 | 30/90 | 26/90 |
| Azure GPT | 78/90 | 46/90 | 45/90 |
| Microsoft Decision-1.1 on Azure | 69/90 | 28/90 | 23/90 |

The retained hosted versions were `jev-1.14.0`, `gpt-5.6-sol` and
`microsoft-decision-1.1`. Each Azure cohort had one disconnected request,
preserved and counted wrong. All scores use the full 90-incident denominator.

GPT had the highest observed joint score, but **45 versus 43 is not convincing
evidence that it is more accurate than trees**. Nor do three additional Jev
joint hits establish superiority over Decision-1.1.

Trees were an especially strong practical baseline: roughly 4.45 ms median
prediction time versus 7.84 seconds for the hosted GPT request. These are
pipeline-specific measurements, not controlled hardware comparisons: they
exclude raw telemetry preparation, and the hosted measurement includes network
and service overhead.

This was also not a supervision-matched experiment. Local models used labeled
training incidents; the RCA API calls were zero-shot. Local models scored
candidates before selecting a pair, while hosted decision APIs answered
whole-incident component and fault questions. We compared complete pipelines,
not isolated model architectures.

## 3. Our most revealing number was not on the leaderboard

The Venn candidate classifier achieved approximately **92.7% cross-validation
accuracy**.

That sounds good until we inspect the training data.

The 120 training incidents expanded into 1,623 candidate rows:

- 120 root-cause rows, one per incident.
- 1,503 `not_root` rows.

Always predicting `not_root` would achieve **92.6% training-candidate accuracy**.
That is a class-prior reference, not a separately executed cross-validation
baseline, but it exposes why the headline accuracy was insufficient.

The operational task was not "label most candidates correctly." It was "choose
the correct component and fault for this incident."

There was another shift: training incidents contained 11-16 candidates; test
incidents contained 68-69. Our selector took the largest fault-class probability
across candidates. More candidates create more opportunities for a wrong
candidate to win.

Imbalance, candidate-count shift, numeric-to-text representation and a held-out
system are plausible contributors to the poor result. We did not isolate their
individual effects.

**The finding is not that Venn cannot diagnose faults. It is that this trained
candidate pipeline failed our incident-level objective, despite a reassuring
candidate-level metric.**

That distinction is useful beyond RCA: document retrieval, fraud queues and
agent routing can all involve intermediate predictions whose accuracy is not
the final system's success rate.

## 4. "Available at decision time" needs an executable definition

During development, we found an issue in trace-window construction.

A span can start before a cutoff and finish after it. Filtering only by start
time can admit a completed duration that was not yet knowable at the cutoff.

We corrected the boundaries so baseline spans must finish by the incident
anchor and observation spans must finish by the observation cutoff. We rebuilt
the evidence and retrained, preserving the discarded pilot as an audit artifact.

This is a small implementation detail with a large methodological implication:

> A benchmark is a claim about what the system could have known at a particular
> time, not just which rows were labeled train and test.

Even after that correction, our task remains deliberately retrospective. We
used the known injection timestamp and a five-minute observation window. We did
not demonstrate online incident detection.

## 5. A cheap fit is not a cheap investment

Our RCA Venn head fitted in about **4.58 seconds**, excluding embeddings.
That number says little about the total investment.

The actual work included defining labels, serializing evidence, grouping rows
by incident, protecting the test set, checking imbalance, fitting and calibrating
the head, validating reloads, and preparing serving and evaluation paths.

Hosted Jev and Decision APIs remove task-specific model fitting and much model
operation. They do not remove evidence design, integration, evaluation, access
control, governance or ongoing request cost.

We also should not turn wallet funding into a per-decision price. Exact
benchmark-attributable USD spend was not measured. We retained request attempts
and returned token usage rather than inventing a precise cost comparison.

The adoption question is therefore:

> Will the control, privacy, latency or amortized economics of a local model
> justify maintaining its data and model lifecycle?

For stable, repeated tasks with suitable labels, that investment may make sense.
For changing tasks or limited labels, a hosted service may be a more practical
starting point. Neither conclusion bypasses evaluation.

## 6. Similar interfaces do not imply identical models

Venn's evidence-and-options framing reminded us of NLI and cross-encoders.
That is a useful conceptual connection, but not an architectural identity.

Our fitted Venn path embedded each candidate's evidence with a frozen reader,
then applied learned linear scores, `Wz + b`, followed by temperature-scaled
probabilities. It was not jointly encoding every evidence-hypothesis pair like
a typical NLI cross-encoder.

This describes our fresh linear configuration, not every Venn path. We did not
run an NLI or cross-encoder baseline, and we did not reverse-engineer Jev or
Decision-1.1. The related project's mechanism research should not be mistaken
for evidence about every service sharing a similar API.

## Where we stop, before the next rabbit hole

This checkpoint establishes a reproducible comparison of **bounded decisions
from fixed evidence**. It does not establish:

- Autonomous investigation, tool selection or topology-aware reasoning.
- Online detection, causal identification from interventions, or safe remediation.
- Reliable abstention or calibrated incident-level confidence under system shift.
- Benefits from reader fine-tuning, LLM fine-tuning or a more elaborate agent.

We built a reusable local training path and optional Azure workflows, but the
completed hosted Azure inference runs should not be confused with remotely
validated Azure ML training.

The next chapter can explore network RCA, topology and agentic investigation.
The question to carry into it is not immediately "which model should we
fine-tune?"

It is:

> Is the bottleneck missing evidence, the representation of that evidence, or
> the mechanism selecting the answer?

An agent might acquire missing evidence. A topology-aware representation might
preserve relationships our summaries omit. Fine-tuning might improve a
well-defined decision. Those are different hypotheses, not interchangeable
upgrades.

For now, the most valuable lesson is this: **before investing in a more capable
decision-maker, make sure the decision contract and the unit of success are
the ones you actually care about.**

## Evidence and further reading

- [Technical walkthrough](writeup.md): data contracts, exact Venn shapes, code,
  API requests, training and reproduction commands.
- [Project README](README.md): setup and config-driven execution.
- [CFPB results](runs/cfpb-linear/evaluation/report.html).
- [Five-way RCA results](runs/rcaeval/evaluation-azure/report.html) and
  [machine-readable metrics](runs/rcaeval/evaluation-azure/metrics.json).
- [RCAEval source](https://huggingface.co/datasets/phamquiluan/RCAEval/tree/8b6c06a7a15bcecdbf70b611a13b789c5925dc17).
- [`llm-decisions` README](https://github.com/karolzak/llm-decisions/blob/490dc0b258b5ae9d98b6b6988c00f85793d6f405/README.md)
  and [evidence-rated mechanism summary](https://github.com/karolzak/llm-decisions/blob/490dc0b258b5ae9d98b6b6988c00f85793d6f405/docs/summary.md).
  Related-work descriptions above refer to that pinned revision, reviewed
  December 1, 2026; we did not rerun its experiments.
