# Decision Model Lab: from a decision question to a reproducible comparison

**A presenter-ready 30-45 minute walkthrough. Results snapshot: December 1, 2026.**

This session explains what we built, how to run it, what data Venn actually needs,
how the hosted APIs are called, and what the results do and do not establish.
The working project is `decision-model-lab`; the Python package is `venn_lab`
and the command is `venn-lab`. Those names intentionally differ for compatibility.

The central lesson is:

> Define the decision, decision-time evidence, labels and evaluation unit before
> choosing an embedding model, a decision API, or an LLM.

This is not a demonstration that one model category universally wins. We obtained
different answers on a natural-language routing task and a numeric diagnosis task.

## Session plan

Use the retained reports for the live session. Full telemetry preparation, reader
embedding and paid API sweeps have already run; do not make the audience wait for them.
Code blocks marked **paid** are walkthrough material, not default live-demo steps.

| Minutes | Topic | What to show |
|---|---|---|
| 0-3 | The question and terminology | The architecture diagram below |
| 3-8 | What we built and measured | CFPB report, then the five-way RCA report |
| 8-14 | Dataset, evidence and labels | `rca_data.py`, prepared case/answer files |
| 14-24 | Venn's data contract and shapes | Row schema, vectors, class balance and grouping |
| 24-31 | Training and code walkthrough | `embedding.py`, `training.py`, `rca_models.py` |
| 31-37 | Running it and calling APIs | Configs, native Decision route, report regeneration |
| 37-42 | Lessons and adoption decisions | Where each approach fits; what to test next |

For **30 minutes**, omit the optional private-data and HTTP-serving walkthroughs,
and explain rather than execute the fresh-training commands. For **45 minutes**,
use the last three minutes for the private-data readiness checklist or questions.
The appendices are reference material, not additional slides to read verbatim.

## 1. What question were we trying to answer?

We wanted to compare practical ways to turn evidence into a constrained answer:

```text
Decision-time evidence
        |
        +--> text features -------------> logistic regression
        |
        +--> frozen text reader --------> trained Venn head
        |
        +--> numeric features ----------> boosted trees
        |
        +--> state + choice questions --> Jev / Microsoft Decision API
        |
        +--> instructions + evidence ---> GPT with structured output
```

Not every branch was applied to every dataset. TF-IDF was the complaints baseline;
numeric trees were the RCA baseline.

### Terminology matters

- **A decision task** has an input, an allowed answer space and a measurable target.
  Examples: select a complaint product; identify a failed component and fault.
- **Venn in this project** means a local pipeline with a frozen embedding reader
  and a freshly fitted classification head. Venn is also decision-model software;
  it is not conceptually the opposite of a decision model.
- **Hosted decision APIs** here mean Jev and Azure Microsoft Decision-1.1:
  send a state, questions and criteria; receive choices and probability distributions.
- **GPT here** is a general-purpose model constrained to a diagnosis JSON schema.
  We did not run an investigative tool-using agent.
- **Training** here updates Venn's small head or fits a classical classifier.
  It does not fine-tune the reader, GPT, Jev or Decision-1.1.

We began with semantic text classification, then moved toward network/software
root-cause analysis. OpenRCA and autonomous-network reasoning motivated the work,
but this repository's implemented RCA benchmark is **RCAEval RE2**.
It is not a completed OpenRCA adapter, NeMo fine-tuning recipe or autonomous remediation system.

**Presenter prompt:** "Are we learning to identify a condition, or learning which
action will actually improve an outcome?" Our experiments establish the former only.

## 2. What have we actually done?

### 2.1 Experiment A: consumer-complaint product routing

We downloaded the official CFPB November-December 2024 narrative archive and built
a balanced four-product dataset:

| Split | Rows | Per product |
|---|---:|---:|
| Training | 800 | 200 |
| Calibration | 200 | 50 |
| Test | 400 | 100 |

Products were bank accounts, credit cards, debt collection and mortgages.
The input was the complaint narrative, prefix-limited to 4,000 characters.
The label was the consumer-selected product, not an independent expert adjudication.

We compared:

| Approach | Correct / 400 | Accuracy | Median / p95 response |
|---|---:|---:|---:|
| TF-IDF + logistic regression | 353 | 88.25% | 0.25 / 0.78 ms |
| Frozen reader + trained Venn linear head | 350 | 87.50% | 24.75 / 56.41 ms |
| Jev zero-shot | 366 | 91.50% | 157.15 / 193.71 ms |
| Jev + three retrieved training examples | 371 | 92.75% | 162.20 / 196.00 ms |

TF-IDF converts words and word pairs into weighted sparse features; logistic
regression learns product scores from them. It is not an embedding model.

The retrieval condition attached three similar **training** complaints and their
labels to each new query. That is in-context evidence, not Jev fine-tuning.
Its recorded request latency excludes the embedding/search that prepared those neighbors.
The Venn figure includes fresh text embedding, not just scoring cached vectors.

We also checked same-reader nearest-neighbor and generic Venn controls. They did
not beat the trained specialist. A bounded residual-head experiment was substantially
worse; that is not proof that all residual configurations would fail.

**What we learned:** a cheap lexical baseline was highly competitive; the trained
local specialist was useful but did not beat it. Hosted decision APIs showed value
on this text task, with different adaptation and deployment costs.

Open [the CFPB report](runs/cfpb-linear/evaluation/report.html).

### 2.2 Experiment B: component and fault diagnosis

We used **all 270 RE2 incidents**, not the entire upstream RCAEval collection:

| Split | Incidents | Systems |
|---|---:|---|
| Training | 120 | Online Boutique + Sock Shop, repetitions 1 and 2 |
| Calibration | 60 | Those systems, repetition 3 |
| Test | 90 | Train Ticket: a held-out system |

Each test incident has one injected fault. The model must select:

1. The root-cause component.
2. Its fault family: `cpu`, `mem`, `disk`, `delay`, `loss` or `socket`.

The strict success metric requires **both** to be correct.

| Approach | Successful responses | Component correct | Fault correct | Both correct | Median / p95 |
|---|---:|---:|---:|---:|---:|
| Trained Venn candidate head | 90/90 | 45 (50.0%) | 17 (18.9%) | 5 (5.6%) | 1,414.66 / 1,455.43 ms |
| Numeric features + boosted trees | 90/90 | 68 (75.6%) | 52 (57.8%) | 43 (47.8%) | 4.45 / 6.97 ms |
| Jev (`jev-1.14.0`) | 90/90 | 71 (78.9%) | 30 (33.3%) | 26 (28.9%) | 296.74 / 402.94 ms |
| Azure GPT (`gpt-5.6-sol`) | 89/90 | 78 (86.7%) | 46 (51.1%) | 45 (50.0%) | 7,836.09 / 24,865.00 ms |
| Azure Decision (`microsoft-decision-1.1`) | 89/90 | 69 (76.7%) | 28 (31.1%) | 23 (25.6%) | 1,019.75 / 2,313.23 ms |

All accuracies use the **90-incident denominator**. GPT and Decision each had one
`RemoteDisconnected` request, preserved and counted incorrect, not silently replayed.
Their latency summaries cover their 89 successful responses.

The newer Azure GPT cohort is a fresh run, not the original 39 OpenAI responses
combined with 51 responses from another host.

**Interpretation:**

- GPT had two more joint hits than trees. That is not an established accuracy win.
- Trees are the strongest practical baseline in this particular comparison:
  near GPT's observed joint score at much lower measured inference latency.
- Jev and Decision-1.1 were close. Three additional Jev joint hits do not establish
  a reliable advantage between those services.
- Venn's current numeric-to-text candidate pipeline performed poorly. Do not hide that.

An exploratory paired incident bootstrap gave a GPT-minus-trees joint difference
of +2.22 percentage points, with an approximate 95% interval of -8.89 to +13.33.
For Jev-minus-Decision, it was +3.33 points, interval -3.33 to +11.11.
These are exploratory estimates; repeated service/fault configurations can make
incident-level resampling optimistic.

Open [the five-way RCA report](runs/rcaeval/evaluation-azure/report.html).

### 2.3 What makes this comparison fair, and what does not?

We verified the same 90 incident IDs, prepared-data fingerprint and numeric facts.
Decision-1.1 received the same Jev state and question bodies, apart from the model name.
GPT received those numeric facts in its structured-output request.

But "same evidence" does **not** mean identical learning:

- Venn and trees used labeled training incidents.
- The RCA APIs were zero-shot: no retrieved demonstrations or weight updates.
- Local models score candidates, then select a pair. Jev/Decision answer two
  whole-incident choice questions. GPT generates one constrained pair.
- Model pretraining exposure, hardware, serving location and tokenization differ.

This compares complete pipelines, not a controlled architecture-only ablation.

## 3. Dataset: from raw telemetry to decision-ready evidence

### 3.1 Where is the data?

| Asset | Location / source |
|---|---|
| Prepared RCA evidence | `data/rcaeval-re2/cases.jsonl` |
| Separate RCA answers | `data/rcaeval-re2/answers.jsonl` |
| Protocol and file checksums | `data/rcaeval-re2/manifest.json` |
| Raw source paths and hashes | `data/rcaeval-re2/source-lock.json` |
| Original RCA dataset | [RCAEval on Hugging Face](https://huggingface.co/datasets/phamquiluan/RCAEval) |
| Exact RCA source version | [Pinned dataset tree](https://huggingface.co/datasets/phamquiluan/RCAEval/tree/8b6c06a7a15bcecdbf70b611a13b789c5925dc17) |
| Original complaints | [CFPB official archives](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/) |

The prepared RCA files occupy about **8.6 MiB**. Cached raw RCA source telemetry
occupies about **2.44 GiB**. Public results and the small prepared RCA dataset are
Git-allowlisted; raw downloads, weights, environments and arbitrary private runs are not.

The adapter explicitly accepts the pinned **RE2** source. Changing `"suite"` to
another suite is not enough: its schema, evidence and split must be audited first.

### 3.2 What did the raw inputs look like?

Metrics are a time-indexed table, conceptually:

```text
time           component-A_cpu   component-A_mem   component-B_cpu   ...
epoch seconds  number            number            number            ...
```

The code splits each measurement column on its final underscore into component
and channel. It also reads traces where available:

```text
startTimeMillis, duration, serviceName, traceID,
spanID, parentSpanID, statusCode
```

Trace start times are milliseconds; durations are microseconds. These units are
not interchangeable. Online Boutique and Train Ticket provide traces in this
experiment; Sock Shop does not. Logs are not inputs.

### 3.3 What did every model actually see?

`rca_data.evidence()` produces fixed summaries for each eligible component.
It does not accept a ground-truth component or fault argument.

There are **11 channels**:

```text
cpu, mem, diskio, socket, workload, error, latency-50, latency-90,
trace_duration, trace_self_duration, trace_error
```

Each channel has four numbers:

| Position | Meaning |
|---|---|
| `shift` | Recent median minus baseline median, divided by a guarded baseline scale |
| `log_ratio` | Log ratio of absolute recent and baseline medians, with small offsets |
| `tail_shift` | Recent p90 minus baseline median, divided by the same scale |
| `observed` | 1 if both periods contain enough finite observations; otherwise 0 |

The scale is the maximum of baseline IQR, 1% of the absolute baseline median and
`1e-6`. Shifts are clipped to +/-100, log ratios to +/-12, and statistics are rounded
to three decimals. Each period needs at least three finite observations.
Missing evidence is encoded as `[0,0,0,0]`; it is not the same as observed zero change.

There are also 11 context values: the largest-absolute median shift across all
components for each channel, retaining its sign.

Therefore:

```text
11 channels x 4 statistics + 11 context values = 55 features per candidate
```

Trees receive those 55 numbers directly. Venn receives a JSON text serialization
of the same candidate measurements and context, then embeds it. Hosted APIs receive
all candidates' measurements, with common context supplied once.

An illustrative candidate is shaped like this; the measurements/context objects
in real data include every channel, not only the CPU entry shown here:

```json
{
  "component": "c003",
  "measurements": {"cpu": [8.2, 0.7, 11.4, 1.0]},
  "context_max_shifts": {"cpu": 8.2}
}
```

The incident's `candidates` array contains a `component`, serialized `text` and
55-element `features` list for each candidate. The separate answer record is:

```json
{"id":"illustrative-incident","component":"c003","fault":"cpu"}
```

The answer is **not appended to the input text**. Original service names and
case paths are not API evidence; filenames can encode the answer.
Component IDs are deterministically shuffled opaque IDs per incident.
Candidates come from the metric schema, not a gold-conditioned shortlist.

### 3.4 The time boundary was part of the task definition

We used five minutes before and five minutes after the **known injection time**.
That is an oracle-anchored retrospective diagnosis, not online alert detection.
Baseline metric times are before the anchor; observation times run from the anchor
through its cutoff.

A trace span must be completed within the relevant boundary. A baseline span that
finishes after the anchor, or an observation span finishing after the cutoff, is
excluded. Merely checking its start time would leak future duration information.
Null trace status is missing, not automatically an error.

We caught that span-completion issue, preserved the initial pilot for audit,
corrected the extractor, and retrained/reran the final experiment. The discarded
pilot does not contribute to final model scores.

Trace self duration is an approximation: parent duration minus summed child
durations, floored at zero. It does not interval-union overlapping children.

**Presenter prompt:** "Would this exact field have been available at the moment
we claim to make the decision?" Apply that to every feature.

## 4. Venn's data requirements and exact shapes

This is the most important section when moving to a private dataset.

### 4.1 The supported input contract is labeled decision examples

For the generic text pipeline, import CSV or JSONL:

| Field | Requirement |
|---|---|
| `id` | Unique, nonempty string or integer |
| `text` | Nonempty decision-time evidence as a string |
| `label` | Exactly one key from the task's label dictionary |
| `split` | `train`, `calibration` or `test`; alternatively use dates and cutoffs |
| `group_id` | Strongly recommended for related examples; controls split/CV grouping |
| `date` | Optional unless deriving temporal splits; must agree with declared cutoffs |

Authored schema illustration, **not enough rows to train**:

```jsonl
{"id":"r001","text":"I cannot sign in after a password reset.","label":"access","split":"train","group_id":"g001"}
{"id":"r002","text":"An invoice contains an incorrect charge.","label":"billing","split":"calibration","group_id":"g002"}
{"id":"r003","text":"A refund has not appeared on my statement.","label":"billing","split":"test","group_id":"g003"}
```

CSV uses the same columns, for example `id,text,label,split,group_id`.
Do not pass Python dictionaries, raw arrays or telemetry files as `text`.
Explicitly serialize the evidence your application is allowed to use.
Extra CSV/JSONL columns are discarded by the importer: adding a `cpu_p95` column
does not automatically make it a model feature.

The task definition describes what the labels mean:

```json
{
  "name": "my-private-routing",
  "instructions": "Which team owns this request? Follow the supplied label definitions.",
  "labels": {
    "access": "Login, password, identity verification, and permission requests.",
    "billing": "Invoices, charges, payment disputes, and refunds."
  },
  "max_chars": 4000,
  "deduplication": "exact",
  "seed": 42
}
```

That example already exists at [examples/private-task.json](examples/private-task.json).

Important importer rules:

- Declare 2-256 described labels, with lowercase identifier keys; `none` is reserved.
- Every split must contain every label. Training needs at least five distinct
  retained examples per label. This is a validation minimum, not a promise of quality.
- Provide enough independent training groups for the requested CV folds.
- An explicit group cannot cross splits. Repeated IDs, inconsistent labels for
  duplicate private text, and private duplicate text crossing splits are rejected.
- Use exact deduplication unless template normalization is genuinely appropriate.
- The importer prefix-limits text according to `max_chars`. The reader separately
  rejects overlong token sequences rather than silently truncating them.

If incident, customer, site or session relationships create correlated records,
design grouping deliberately. One incident's candidate rows must never become
independent train/test examples.

### 4.2 Raw telemetry is not Venn's tensor input

The implemented path is:

```text
Raw record / incident
    -> allowed evidence
    -> one text per supervised example
    -> frozen reader
    -> 768-dimensional vector
    -> task-specific classification head
```

We used the pinned `google/embeddinggemma-2` reader, its `Classification` prompt,
float32 computation/output and explicit L2 normalization.
The profile is defined in `embedding.profile()`, with exact revision constants in
`src/venn_lab/__init__.py`.

For `N` examples and `K` labels, `vectors.npz` contains:

| Array | Shape | Meaning |
|---|---|---|
| `states` | `(N, 768)` | One float32 unit-length vector per example |
| `question` | `(768,)` | Embedded task instructions |
| `options` | `(K, 768)` | Embedded label descriptions in the recorded label order |
| `ids` | `(N,)` | IDs aligned exactly with rows and state vectors |

A training batch of eight texts produces `(8,768)`, not `(8,55)`.
The 55 numeric features are the RCA tree input, **not** the Venn head's input.

This project deliberately fixes a reader profile. Another model producing 768
numbers is not interchangeable. Changing reader, revision, prompt or normalization
requires compatible code/profile changes, new embeddings and a refitted head.
Cache keys include both the profile and exact text.

### 4.3 Actual complaint shapes

```text
states:                  (1400, 768), float32
question:                (768,), float32
options:                 (4, 768), float32
training rows:           800
calibration rows:        200
held-out test rows:      400
```

The learned linear head's saved arrays are `W: (4,768)` and `b: (4,)`.
The current upstream implementation stores those head arrays as float64; that is
distinct from the float32 reader embeddings.

### 4.4 Actual RCA shapes: one row per candidate

We did **not** train a classifier over fixed service names. Unseen services would
make such a label space unsuitable.

Instead, `rca_data.supervised()` creates a row for each component candidate:

```text
Root candidate       -> its actual fault family
Every other candidate -> not_root
group_id             -> incident ID
```

The seven head labels are `cpu`, `mem`, `disk`, `delay`, `loss`, `socket`, `not_root`.

| Split | Incidents | Candidate rows | Root rows | `not_root` rows |
|---|---:|---:|---:|---:|
| Train | 120 | 1,623 | 120: 20 per fault | 1,503 |
| Calibration | 60 | 811 | 60: 10 per fault | 751 |
| Test | 90 | 6,125 | 90: 15 per fault | 6,035 |
| Total | 270 | 8,559 | 270 | 8,289 |

```text
Venn states, all candidate rows:     (8559, 768), float32
Venn options:                       (7, 768), float32
Numeric features, all candidates:    (8559, 55)
Venn head W / b:                     (7, 768) / (7,), saved float64
```

Training/calibration incidents have 11-16 candidates; test incidents have 68-69.
For one 68-candidate test incident:

```text
68 candidate texts
    -> embeddings (68,768)
    -> class probabilities (68,7)
    -> select highest fault-class probability across candidate/fault pairs
    -> one {component, fault} diagnosis
```

`not_root` participates in training but is excluded from that final pair selection.
It is **not** an incident-level healthy/OOD/abstention output.

### 4.5 Why the counts matter more than the headline row total

There are 120 independent training incidents, not 1,623 independent incidents.
There are only **20 positive training examples per fault**, not thousands.
At test time the candidate search is also much larger.

The fitted Venn report shows approximately **92.7% candidate-level CV accuracy**.
However:

```text
Always predict not_root:
1503 / 1623 = 92.6% on training candidates
```

So a superficially high candidate accuracy can coexist with poor incident diagnosis.
The head was selected by grouped CV **log loss**, not by that accuracy figure.
Neither statistic substitutes for held-out component/fault ranking.

The trees used balanced class weights; Venn's fitted linear head used no class
weighting in this run. Numeric information encoded as language, limited positive
supervision, class imbalance, candidate-count shift and cross-system generalization
are plausible contributors. We have **not** isolated their individual effects.

This is a reason for controlled development-set experiments, not permission to
tune repeatedly on these 90 test cases.

### 4.6 What does "training Venn" mean mathematically?

For the fresh linear family, conceptually:

```text
z = normalize(reader(text))       # reader is frozen
logits = W @ z + b                # learn task-specific W and b
p = softmax(logits / T)           # temperature T fitted separately
```

For RCA, that is 5,383 weight/bias coefficients: `7*768 + 7`.
It is a small head, but the complete runtime also needs the reader and the
upstream service's base assets. Do not equate head size with deployment footprint.

The training boundary is explicit:

1. Fit weights on training examples.
2. Choose regularization by grouped CV inside training.
3. Use calibration examples for temperature.
4. Pass no test examples to `register_family`.
5. Reload the persisted model and verify prediction agreement.

The RCA head selected `C=100` from the predeclared grid through three-fold grouped
CV. The complaints head selected `C=10` through five-fold CV. These were training
selections, not adjustments made after examining test scores.

The upstream metadata still says `calibrated: false`, because no independent report
slice was supplied for its certification process. Fitting a temperature does not
certify calibration under distribution shift or establish an OOD guarantee.
Adding a new label requires refitting; editing its description is not a zero-shot
extension of the trained linear classifier.

## 5. Code walkthrough: follow one incident through the system

### 5.1 Map of the repository

| File | Main entry points | Responsibility |
|---|---|---|
| `configs/rcaeval.json` | Dataset/protocol settings | Source, split, time windows, default hosted models |
| `configs/rcaeval-run.json` | Workflow sections | Paths, device, budgets, local training and Jev |
| `src/venn_lab/cli.py` | `parser`, `run` | Converts config sections into validated stage arguments |
| `src/venn_lab/rca_data.py` | `prepare`, `evidence`, `supervised` | Downloads, evidence extraction, candidate labels |
| `src/venn_lab/data.py` | `prepare`, `import_rows` | Generic text/CSV/JSONL validation and splitting |
| `src/venn_lab/embedding.py` | `Reader`, `embed_dataset`, `load_embeddings` | Pinned reader, cache, vector identity |
| `src/venn_lab/training.py` | `train`, `service_for`, `answers` | Register, persist, reload and call Venn families |
| `src/venn_lab/rca_models.py` | `fit`, `choose` | Fit Venn/trees; turn candidate scores into diagnoses |
| `src/venn_lab/rca_api.py` | `requests_for`, `plan`, `execute`, `validate` | Hosted requests, auth, budgets, journals |
| `src/venn_lab/jev.py` | `validate_answer`, `append_event`, `latest_events` | Shared choice validation and durable events; CFPB API path |
| `src/venn_lab/rca_report.py` | `score`, `evaluate` | Identity checks, scoring, latency and HTML/JSON |
| `src/venn_lab/azure.py` | `rca_training_job` | Allowlisted public Azure ML modeling job |

The tests are useful executable documentation: inspect `test_rca.py`,
`test_rca_decision.py`, `test_training.py` and `test_gitignore.py`.

### 5.2 Prepare and validate

In `rca_data.prepare()`, source files are downloaded at the pinned revision and
hashed. Candidate extraction uses time windows and telemetry, not the known answer.
The answer lookup labels the resulting candidates separately.

`load_prepared()` rechecks the protocol/source and prepared-file checksums.
`supervised()` converts cases into the row contract required by the existing trainer.
The generic importer is a different adapter: it validates private text examples and
marks them local-only.

### 5.3 Embed, without contaminating fitting

`embed_dataset()` writes vectors for all rows, plus the question and descriptions.
That includes test rows for caching/evaluation convenience.

**Computing a frozen test embedding is not fitting on test data.** The relevant
boundary is that reader weights are unchanged and test vectors/labels are excluded
from the family fitter.

The SQLite cache is content-addressed. It saves completed batches and can reuse
exact profile/text matches. `load_embeddings()` verifies row IDs, order, task,
profile and vector-file checksum; shape alone is not sufficient.

### 5.4 Register the trained family

In `training.train()`, only train and calibration examples enter this structure:

```python
example = {
    "state": state_vector.tolist(),  # a flat 768-element vector during registration
    "label": "cpu",
    "group_id": incident_id,
}
```

Registration calls the actual upstream service, not a hand-written replacement.
The relevant call is shaped as follows; variables and split indices are assembled
by `training.train()`:

```python
report = service.register_family(
    "specialist",
    examples,
    options=options,
    instructions=question_vector,
    seed=42,
    form="linear",
    split=split,  # train indices, selection/calibration indices, empty report list
    cv={"folds": 3, "max_epochs": 24},
)
```

These are indices into the non-test `examples` list, not blindly reused indices
from the full 8,559-row file. `max_epochs` is relevant to iterative fitting forms;
the fresh linear run's metadata reports no epochs.

At inference, the service's **request contract differs** from the registration row:

```python
result = service.decide(
    {
        "state": {"vector": state_vector.tolist()},
        "questions": {
            "category": {
                "type": "Choice",
                "family": "specialist",
                "instructions_vec": question_vector,
                "options": options,
            }
        },
    }
)
```

Here `question_vector` and option vectors are the persisted list representations
constructed by `question_for()`. Follow that helper rather than guessing field names.

### 5.5 Fit trees and select an incident diagnosis

`rca_models.fit()` fits a `HistGradientBoostingClassifier` on the training candidate
matrix. Important fixed settings include 100 iterations, 15 leaves, minimum leaf
size 10, learning rate 0.1, balanced class weights, no early stopping and seed 42.

`choose()` aligns probability columns with the six fault labels, finds the largest
candidate/fault score and returns its component and fault. This is also why a
candidate classifier is not automatically an incident-level success metric.

Both persisted classifiers are checked after reload. For Venn test timing, the
reader freshly encodes every candidate and checks those vectors against the pinned
cache. This prevents a cached-head microbenchmark being mislabeled as fresh inference.

The observed Venn family fit was about 4.58 seconds, and tree fit about 1.15 seconds.
Those are **not** end-to-end times including telemetry preparation, reader loading,
all embeddings and the 90-incident fresh-reader evaluation.

### 5.6 Score without making another model call

`rca_report.evaluate()` combines:

```text
local-predictions.jsonl            -> Venn and trees
api/results.jsonl                 -> Jev
azure-gpt/results.jsonl           -> fresh Azure GPT cohort
azure-decision/results.jsonl      -> Microsoft Decision cohort
answers.jsonl                    -> scoring only
```

It verifies dataset/test IDs and request-plan fingerprints, rejects incompatible
journals and mixed resolved-model cohorts for GPT/Decision, and writes:

```text
report.html       human-readable comparison
metrics.json      metrics, provenance, usage and caveats
predictions.jsonl paired incident predictions and answers
```

All-attempted runs can be complete **with failures**. Missing/unattempted incidents
make a run pending; its displayed accuracy is withheld. Failure and uncertainty
counts must remain visible alongside the score.

## 6. How to run this

### 6.1 Mode A: inspect retained results, no model downloads or API calls

Run from the repository root, not its parent. On a **new machine**, use Python 3.12
and install the package in a fresh environment:

```bash
cd decision-model-lab
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[rca,azure,dev]'
```

On this Spark, the environment already exists: do not recreate it.
For Spark CUDA setup and its tested wheel versions, use [README section 3](README.md#3-dgx-spark-setup).
Do not apply the ARM64 Spark environment lock unchanged to a different Azure platform.

Regenerate the **five-way** report:

```bash
.venv/bin/venn-lab rca-run report --config configs/rcaeval-azure-decision.json
```

Open `runs/rcaeval/evaluation-azure/report.html`. No Entra login, reader checkpoint
or inference call is required for this report-only command.

**Important current configuration detail:** the Decision workflow's report section
includes `decision_api`; the GPT workflow's report section does not. Use the Decision
config for five-way reporting. The GPT-only config can produce a four-way report
at the same output path; do not accidentally replace your five-way presentation with it.

### 6.2 Mode B: reproduce local modeling in fresh output paths

Do not overwrite the retained benchmark while experimenting. Save a copy of the
following workflow as `configs/my-reproduction.json`:

```json
{
  "prepare": {
    "config": "configs/rcaeval.json",
    "output": "data/rcaeval-reproduction"
  },
  "fit": {
    "data": "data/rcaeval-reproduction",
    "output": "runs/rcaeval-reproduction/models",
    "device": "cuda",
    "offline": true
  },
  "report": {
    "data": "data/rcaeval-reproduction",
    "modeling": "runs/rcaeval-reproduction/models",
    "output": "runs/rcaeval-reproduction/evaluation"
  }
}
```

For a full replay from pinned raw telemetry:

```bash
.venv/bin/venn-lab download-models
.venv/bin/venn-lab rca-run prepare --config configs/my-reproduction.json
.venv/bin/venn-lab rca-run fit --config configs/my-reproduction.json
.venv/bin/venn-lab rca-run report --config configs/my-reproduction.json
```

To avoid downloading/reprocessing raw telemetry, instead set `fit.data` and
`report.data` to the checked-in `data/rcaeval-re2` and skip `prepare`.
This is usually the better modeling demonstration.

Use `device: "cpu"` without CUDA. `offline: true` requires the pinned model assets
already cached; `download-models` obtains them in advance. Config paths are relative
to the working directory. Fresh names are ignored by default until explicitly reviewed.

The built-in `rca-fit` stage fits both Venn and trees, persists them, and evaluates
the entire held-out test set. Re-running it can reuse compatible existing training
artifacts, but still performs fresh-reader test inference.

### 6.3 Mode C: new hosted API runs

Existing cohorts are finished, including their recorded failures. To make a **new**
paid cohort, copy the corresponding config and change its output path before planning.

| Provider | Existing template | New-run settings |
|---|---|---|
| Jev | `configs/rcaeval-run.json`, `api` section | New `output`, `providers: "jev"`, explicit attempt cap; key via environment/local file |
| Azure GPT | `configs/rcaeval-azure-gpt.json` | Resource URL, deployment name in `gpt_model`, new `output`, reasoning/output limit and cap |
| Azure Decision | `configs/rcaeval-azure-decision.json` | Resource URL, `decision_model`, new `output`, separate cap; no GPT-only settings |

Keep the same prepared data to compare the same incidents. In the new report config,
point `gpt_api` or `decision_api` at the new cohort and choose a new report output.
Keep existing local/Jev inputs if reusing those results. Configured model names are
deployment names on Azure, not necessarily catalog IDs.

For Azure, obtain an authorized Entra login with the relevant resource inference
role. For Azure OpenAI, the documented role is `Cognitive Services OpenAI User` or
equivalent permission; subscription Reader alone is insufficient.

```bash
az login
az account set --subscription YOUR_SUBSCRIPTION

# Read-only plan: inspect the public evidence and intended model.
.venv/bin/venn-lab rca-run plan --config configs/my-decision-run.json

# PAID: explicit public-data consent and the config's cumulative attempt cap.
.venv/bin/venn-lab rca-run api --config configs/my-decision-run.json \
  --execute --allow-public-api
```

The second command is not part of the default live talk. The first requires that
you have created/edited `my-decision-run.json`; placeholders are deliberately rejected.
Entra can also use managed/workload identity through `DefaultAzureCredential`.
Where supported by your installed Azure Identity version, the retained runs'
`AZURE_TOKEN_CREDENTIALS=AzureCliCredential` setting selects CLI credentials explicitly.

Jev credentials use `TYPESAFE_API_KEY`, `JEV_API_KEY` or `api.jev_key_file`.
Direct OpenAI supports `OPENAI_API_KEY` or its local key file.
Never put key values into workflow JSON, slides, shell arguments or Git.
Credential files are parsed as data, not executed.

### 6.4 What exactly is sent over the wire?

The native decision contract is:

```text
{
  model: deployment/model name,
  state: {
    context_max_shifts: shared numeric context,
    candidates: [component ID and measurements for each eligible component]
  },
  questions: {
    component: {type: "choice", instructions: protocol, criteria: component dictionary},
    fault:     {type: "choice", instructions: protocol, criteria: six fault definitions}
  }
}
```

This is a shape diagram, not JSON to paste into a request. The exact executable
payload is saved as each planned row's `request` in `requests.jsonl`.
Inspect it without sending it:

```python
from venn_lab.storage import read_jsonl

item = next(read_jsonl("runs/rcaeval/azure-decision/requests.jsonl"))
body = item["request"]
print(body["model"])
print(list(body["questions"]))        # component, fault
print(len(body["state"]["candidates"]))
```

| API | Route | Authentication |
|---|---|---|
| Jev | `https://api.typesafe.ai/v1/systemone` | Bearer API key |
| Azure GPT | `/openai/v1/responses` | Entra scope `https://ai.azure.com/.default` |
| Azure Decision-1.1 | `/providers/microsoft/v1/systemone` | Entra scope `https://cognitiveservices.azure.com/.default` |

Both Azure routes are derived from a validated resource URL. Decision is **not**
called through GPT's Responses route. Its adapter rejects GPT-specific reasoning
and output-token parameters rather than pretending to apply them.

GPT instead receives `instructions`, serialized numeric `input`, `store: false`,
reasoning/output settings and a strict JSON schema with component/fault enums.
Schema validity does not establish that the diagnosis is correct.

Native choice responses contain `choice` and a probability map for each question,
plus resolved model and usage. Validation checks exact label keys, finite probabilities
in [0,1], their sum, choice/argmax agreement and nonnegative token counts.
Those probability maps are per question, not proof of a calibrated joint causal diagnosis.

`post_json()` performs the actual POST; production workflow calls it only through
the planner/executor. It requests a fresh/cached Entra token as needed, refuses
redirects and never persists tokens. Do not bypass the executor in a demo and lose
budget and interruption accounting.

### 6.5 Budgets, failures and resumption are part of reproducibility

The executor writes a `started` event and fsyncs it **before transmission**.
It then appends the sanitized outcome, response latency and reported usage.
Two JSONL lines can represent one attempt; do not count lines as requests.
`latest_events()` resolves the final entry per attempt identity.

`max_requests` is a cumulative **attempt** ceiling for one output directory,
not a per-command or dollar limit. It includes errors and uncertain attempts.

Resume with the same config. Successes and uncertain disconnected/interrupted
calls are not silently repeated. A transient HTTP 429 can be explicitly retried
with `retry_rate_limits: true` and a separately approved cap increase.
An identified `insufficient_quota` is not treated as a transient rate limit.
Other errors are not automatically replayed.

Changing the endpoint, model or request changes the plan identity. Use a fresh
output directory rather than mixing cohorts or deleting journal entries.
An error response may omit usage even if the provider performed work.

## 7. What have we learned about value?

### 7.1 Is there value in hosted decision models?

**Yes, conditionally, and the strongest positive evidence here is the complaints task.**
Jev achieved 91.5% zero-shot and 92.75% with retrieved examples, compared with
87.5% for our local Venn pipeline and 88.25% for TF-IDF/LR.

The useful interface is a constrained choice over described criteria, without
requiring task-specific weight fitting in this project. It is attractive when
labels exist as definitions but a large labeled training set does not.

However, the RCA results do not show that "decision APIs beat ordinary ML":

- Trees outperformed both hosted decision services on joint RCA diagnosis.
- Jev/Decision localized components reasonably well, but fault-family identification
  was much weaker.
- A forced choice cannot recover evidence discarded by the extractor.
- Remote calls add provider availability, network, authorization and data-governance concerns.
- Numeric confidence should not become autonomous remediation authority without
  calibration, abstention and outcome validation.

Decision-1.1's result is useful as another deployment/model cohort. Receiving the
same request contract does not establish identical weights, training or hardware
to Jev, nor are their small score differences a general model ranking.

### 7.2 Is there value in Venn?

**Yes as a tested local specialization path; no measured superiority in these comparisons.**

The complaints experiment showed that a frozen reader plus small fitted head can
produce a useful 87.5% classifier, with local fresh-text inference around 25 ms
median and no hosted inference request. It can keep approved private data and
inference local, provided the surrounding environment is controlled.

Engineering benefits demonstrated here include cached reusable embeddings,
group-aware fitting, calibration separation, persisted/reloaded heads, export
and a local prediction API.

But it did not beat TF-IDF/LR on complaints and it failed badly on the current RCA
candidate representation. A head cannot reliably recover signal the reader fails
to represent. Embedding structured numbers as language is a design choice, not
automatically an improvement over feeding numbers to a tree.

The fresh linear head is a fixed-taxonomy embedding classifier. It should earn
its place against simpler embedding+linear, lexical and numeric alternatives;
the name "Venn" is not evidence that it is uniquely better.
Broader Venn capabilities such as multimodal decisions or outcome-store policies
were not validated by these runs.

### 7.3 What about GPT and end-to-end fine-tuning?

GPT had the best observed component localization and highest joint count in RCA.
That can be useful where broader interpretation matters, but here trees nearly
matched the joint count with a very different cost/latency profile.

The experiment does not test GPT's investigative reasoning over raw logs or tools:
the summary is fixed. Before fine-tuning a whole model, establish:

1. Reliable decision-time evidence and adjudicated labels.
2. A strong simple baseline and a frozen development/test protocol.
3. Repeatable errors that a representation, prompt or tool change does not fix.
4. Enough diverse training incidents, including healthy/unknown cases if required.
5. A fresh evaluation set and measurable deployment benefit.

For autonomous networks, identifying a likely faulty service is not validating
the right remediation. That needs actions, permissions, executable state changes,
recovery measurements, rollback, safety constraints and attention to confounding
and missing counterfactual outcomes.

### 7.4 A practical choice guide

| Situation | First approach worth testing |
|---|---|
| Structured numeric signals and modest labels | Rules plus numeric trees |
| Repetitive vocabulary-driven routing | TF-IDF + linear classifier |
| Semantic text, stable labels, local inference required | Frozen reader + fitted head, including Venn |
| Described choices, scarce task labels, approved remote inference | Hosted decision API |
| Open-ended evidence interpretation or investigation | LLM baseline, with tools only if the task needs them |
| Proposed automatic remediation | Separate outcome/safety evaluation, not this classifier benchmark |

This is a starting hypothesis table, not a production architecture recommendation.

## 8. Costs, limitations and the next experiment

### 8.1 What cost information do we actually have?

For the hosted cohorts selected in the five-way report:

| Service | Attempts / successes | Reported input tokens | Reported output tokens |
|---|---:|---:|---:|
| Jev | 90 / 90 | 2,141,486 | 68,090 |
| Azure GPT | 90 / 89 | 1,394,090 | 45,430 |
| Azure Decision | 90 / 89 | 2,745,763 | 178 |

These are provider-specific accounting units; different token totals do not alone
measure compute, reasoning quality or dollars. Failed calls can have unreported usage.
The recorded $5 Jev credit lasting longer than the exhausted $10 original GPT
credit was a user-reported account observation, not a measured cost per scored case.

Historical RCA activity includes the discarded 105-attempt pilot, 133 corrected
original-host attempts and the two separate 90-attempt Azure cohorts: 418 recorded
attempts across those directories. The original 238 attempts respected its initial
300-attempt ceiling; later Azure runs were separate budgets, not part of that ceiling.
The earlier 800 CFPB Jev calls are another experiment.

No exact Azure dollar spend is established by these journals. [cost.md](cost.md)
contains a provisional larger-run planning estimate, not an invoice; its pricing
assumptions and specific deployment meter need confirmation before spending.
Local hardware/electricity and potential Azure modeling charges are not costed.

### 8.2 What we cannot claim

- General real-world RCA accuracy from 90 injected-failure test incidents.
- Online detection: the experiment uses the oracle injection timestamp.
- Root-cause identifiability when different faults produce indistinguishable summaries.
- A healthy/OOD detector: every incident contains a known-family fault.
- Clean unseen pretraining exposure for public benchmarks.
- Identical adaptation, hardware or authentication overhead across methods.
- Safe autonomous remediation, production calibration or formal confidence guarantees.

### 8.3 What should come next?

Preserve this baseline. Analyze errors by fault and component before broadening
the dataset or fitting a larger model.

Good next experiments, with training/development selection and a fresh final test:

- Separate localization quality from conditional fault classification.
- Test numeric representations, imbalance treatment and candidate ranking objectives.
- Measure performance as candidate count grows, not only aggregate accuracy.
- Audit other RCAEval suites before implementing new evidence adapters.
- Include normal operation, unknown faults, abstention and operational costs.
- Use richer temporal/topological/log evidence only with a clear decision-time contract.

Do not build an "oracle ensemble" that chooses whichever model was right on a test
incident. A routing/combination policy needs its own training/development data.

**Closing takeaway:** start with the best task/evidence design and the cheapest
credible baseline. Our two datasets show why neither an embedding head nor a hosted
decision model should be selected by category name alone.

## Appendix A. A private Venn training pipeline

Use the generic text importer, not the pinned public RCA adapter. Supply real
CSV/JSONL examples matching section 4, with reviewed evidence, enough labels/groups
and train/calibration/test boundaries.

```bash
.venv/bin/venn-lab prepare \
  --input /absolute/path/to/approved-cases.jsonl \
  --task examples/private-task.json --output private/prepared

.venv/bin/venn-lab embed \
  --data private/prepared --output private/embeddings \
  --cache private/cache.sqlite --device cuda --offline

.venv/bin/venn-lab train \
  --data private/prepared --embeddings private/embeddings \
  --output private/model --form linear --offline

.venv/bin/venn-lab evaluate \
  --data private/prepared --embeddings private/embeddings \
  --model private/model --output private/evaluation
```

These require the pinned reader/head assets cached in advance. The task template's
two labels are illustrative; replace them to match your actual dataset.
Prepared private inputs are marked `local-only`. Existing hosted transfer paths
refuse them. Neither a public-data flag nor an Azure identity grants authorization
to move private data. Approved private cloud support would require separate changes
and organizational controls.

Readiness checklist before a private training run:

- What is one prediction, and at what instant is it made?
- What exact evidence exists then, and which extra columns are being discarded?
- Who supplies labels, how noisy are they, and how are ambiguous cases handled?
- How many independent examples/groups exist per class, not merely how many rows?
- Can related entities or incident variants leak across splits?
- Does future traffic contain new services, labels, missing evidence or normal states?
- What does an error cost, and when should the system abstain or ask for help?

Changing the domain generally requires an evidence adapter and task specification,
not just pointing the RCA parser at a private telemetry directory.

## Appendix B. Exposing a trained text model as an API

For a trusted exported complaints/private **text-classification** bundle:

```bash
.venv/bin/venn-lab serve --model artifacts/cfpb-inference --device cpu
```

In a second terminal:

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  --data '{"texts":["An unexpected annual fee appeared on my credit card."]}'
```

`POST /predict` accepts `{"texts":[...]}`, with 1-32 nonempty strings. It embeds
them and returns per-text predictions/probabilities, truncation indicators and
timing/profile metadata. `Predictor.predict()` rejects empty or excessively large
individual inputs; task-level character limits still apply.

This is not an incident-level RCA endpoint: calling a candidate classifier on one
packet does not perform candidate aggregation. RCA needs all candidates and the
`choose()` step. The local service defaults to loopback and is a development interface,
not a production authentication/networking design.

Exported heads may omit the reader; offline deployment then needs its cached pinned
checkpoint. Export with the reader bundled when portability requires it.
Only load trusted `joblib`/model artifacts.

## Appendix C. Azure modeling versus Azure inference

These are separate:

| Workflow | What runs on Azure | Does it call GPT/Decision? |
|---|---|---|
| Azure ML modeling job | Reader embeddings, Venn fitting, trees and local evaluation | No |
| Azure hosted inference cohort | Existing GPT or Decision deployment | Yes, explicit paid opt-in |

Edit the `azure-job` section in `configs/rcaeval-run.json`, replacing compute,
subscription, resource group and workspace placeholders:

```bash
.venv/bin/venn-lab rca-run azure-job
.venv/bin/venn-lab rca-run azure-job --execute --allow-public-cloud
```

The first renders/stages a plan locally. The second submits a potentially billable
job. CPU/GPU modeling specs were SDK-validated, but a successful hosted inference
run does not validate our Azure ML container build or training execution.
Only allowlisted prepared public files and application code are staged.

## Appendix D. Presenter navigation, validation and references

Suggested on-screen order:

1. `runs/cfpb-linear/evaluation/report.html`.
2. `runs/rcaeval/evaluation-azure/report.html`.
3. `configs/rcaeval.json`, then one case's structure without exposing answer paths to a model.
4. `rca_data.evidence()` and `supervised()`.
5. `embedding.Reader.encode()` and `training.train()`.
6. `rca_models.choose()` and the 92.6% majority-class calculation.
7. `rca_api.requests_for()`, native Decision planning and execution journal.
8. The safe five-way report command and the private-data readiness checklist.

To inspect shapes locally without fitting or API calls, where embedding artifacts
have been generated:

```python
import numpy as np

with np.load("runs/rcaeval/models/embeddings/vectors.npz", allow_pickle=False) as data:
    for name in data.files:
        print(name, data[name].shape, data[name].dtype)
```

Embedding files and model weights are not part of the small Git handoff. Their
absence in a clone does not prevent report generation or hosted evaluation.
Do not pretend this optional inspection works before a local modeling run exists.

Relevant checks:

```bash
.venv/bin/ruff check src tests azure/score.py
.venv/bin/ruff format --check src tests azure/score.py
.venv/bin/python -m pytest -q
.venv/bin/python -m pip check
```

Source and operational references:

- [Project README and complete run instructions](README.md).
- [Venn upstream documentation](https://markrussinovich.github.io/venn-vdm/).
- [Pinned Venn source](https://github.com/markrussinovich/venn-vdm/tree/f10c2c91bafb763283d7ceee6bc5c3e2e1f7dcc3).
- [Pinned reader](https://huggingface.co/google/embeddinggemma-2/tree/f9972ac22e696a105c482202646979e33e4b5a1e).
- [RCAEval dataset and revision](https://huggingface.co/datasets/phamquiluan/RCAEval/tree/8b6c06a7a15bcecdbf70b611a13b789c5925dc17).
- [CFPB archive source](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/).
- [Azure OpenAI v1, scopes and resource URLs](https://learn.microsoft.com/en-us/azure/foundry/openai/api-version-lifecycle).
- [Azure Responses API](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/responses).
- [Microsoft Decision API](https://learn.microsoft.com/azure/foundry/foundry-models/how-to/use-foundry-models-microsoft-decision).

No live credentials belong in this document. No new paid inference is needed to
deliver the session using the retained results.
