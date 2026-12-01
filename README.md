# Decision Model Lab: 

A standalone, local-first training pipeline for [Venn](https://markrussinovich.github.io/venn-vdm/).

For a presenter-ready 30-45 minute walkthrough, including Venn's exact training
data and tensor shapes, see [writeup.md](writeup.md).

The reader is frozen; this project trains a small task-specific head, **not Venn's original generic model**.

For the network/software diagnosis experiment, see [RCAEval](#9-rcaeval-component--fault-diagnosis).
Its [config-driven workflow](#run-the-rca-workflow-from-config) covers local training,
Jev, Azure GPT and Decision-1.1 with Entra, and regenerating the final comparison.
The [latest five-way RCA report](runs/rcaeval/evaluation-azure/report.html)
includes both Azure cohorts without rerunning the earlier baselines.
The project directory is `decision-model-lab`; the Python package is `venn_lab`

**Dataset download references**

| Dataset | Original source | Pinned download |
|---|---|---|
| RCAEval (we use all 270 RE2 incidents) | [Hugging Face dataset](https://huggingface.co/datasets/phamquiluan/RCAEval) | [Exact source revision](https://huggingface.co/datasets/phamquiluan/RCAEval/tree/8b6c06a7a15bcecdbf70b611a13b789c5925dc17); `rca-run prepare` downloads the required files |
| CFPB complaint narratives | [Official archive page](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/) | [November-December 2024 ZIP](https://files.consumerfinance.gov/f/documents/CCDB_Export_8_November_2024_through_December_2024.zip); SHA-256 in `configs/cfpb.json` |

## Start with the result

The full comparison was completed on this DGX Spark (ARM64, NVIDIA GB10), with Jev hosted remotely.

- [Open the main HTML comparison](runs/cfpb-linear/evaluation/report.html).
- [Machine-readable results](runs/cfpb-linear/evaluation/metrics.json).
- [Portable inference bundle](artifacts/cfpb-inference/model.json).
- [Bounded residual-head experiment](runs/cfpb-residual/evaluation/report.html).

Public benchmark reports/predictions and the small RCA handoff files are explicitly
allowlisted in `.gitignore` so they can be committed and retained. Once included in the
commit, the reports work in a fresh clone without rerunning paid APIs.
Raw downloads, model weights, embeddings, environments and private/unreviewed runs remain
ignored. The portable inference bundle is local-only until exported on that machine.

**Three approaches, four configurations: the same 400 held-out cases, 100 per product**

| Method | Correct | Accuracy | Median response | p95 response |
|---|---:|---:|---:|---:|
| TF-IDF + logistic regression | 353/400 | 88.25% | 0.25 ms | 0.78 ms |
| Frozen embeddings + trained Venn linear head | 350/400 | 87.50% | 24.75 ms | 56.41 ms |
| Jev zero-shot | 366/400 | 91.50% | 157.15 ms | 193.71 ms |
| Jev + three retrieved training examples | 371/400 | 92.75% | 162.20 ms | 196.00 ms |

The two Jev rows use the same hosted model. "Retrieved examples" changes the
context sent with each complaint; it does **not** mean we trained another Jev
model. See the [worked example](#5-compare-against-jev).

Response times cover all 400 cases, one at a time. TF-IDF includes CPU text
vectorization and classification; Venn includes fresh text embedding on the warm GPU
reader plus the head, not a cached-vector lookup. Both exclude model startup and HTTP
serving. Jev includes network and provider processing; retrieved examples were prepared
beforehand, so its retrieval timing excludes local embedding/search time.
p95 means 95% of observed requests finished within that time. This is a deployment
comparison, not a matched-hardware benchmark.

These are all test rows in the prepared dataset, not the entire source archive.
The 800 training and 200 calibration rows remain separate; Venn was not retrained
or tuned using these test results.

**Additional local controls, on the same 400 cases**

| Method | Accuracy |
|---|---:|
| Same-reader 3-nearest-neighbor voting | 81.00% |
| Venn NearestReference | 77.25% |
| Venn generic head | 46.00% |

**How to read a 95% bootstrap confidence interval (CI).** A measured accuracy
comes from a finite test sample, so it has sampling uncertainty. We draw test
groups **with replacement** (some appear more than once, others not at all),
recalculate the score 1,000 times, and take the 2.5th and 97.5th percentiles.
CFPB resamples complaint groups; RCA resamples individual incidents. Under
representative, sufficiently independent sampling, the method aims to cover the
underlying benchmark score about 95% of the time across repeated studies.
It does **not** mean 95% of predictions are correct, or describe confidence in
one prediction. Related incidents and changes to a new workload can invalidate
that interpretation; this is not a production-performance guarantee.

For a **paired** bootstrap comparison, both models are scored on the same
resampled groups, and the interval describes their accuracy difference in
percentage points. An interval spanning zero does not establish a clear winner
under this analysis.

Venn's 95% bootstrap accuracy interval was 84.0%-90.75%. Its difference from TF-IDF was -0.75
percentage points, with paired bootstrap interval approximately [-4.25, +2.76].
**There is no established Venn accuracy win over that simple baseline.**

Jev with retrieval exceeded Venn by 5.25 percentage points, with paired bootstrap
95% interval [2.0, 9.0] points. Zero-shot Jev exceeded Venn by 4.0 points, with interval
[0.5, 7.75]. Retrieval's additional five correct cases over zero-shot are not, on
their own, proof of a reliable retrieval benefit.

Exactly **800 decision requests** completed successfully, with no failed or uncertain
calls: **40 identical pilot requests reused, 760 new requests**. All responses resolved
to `jev-1.14.0`. Total reported usage was **1,009,347 input and 41,983 output tokens**.
No monetary cost is inferred from those counts.
The original credential file is outside this project; its contents were not copied or executed.

The reader embedded 1,400 cases plus the question/options in about 66 seconds.
The linear family fit and calibrated in about 4.75 seconds on CPU, and survived export/reload.
The report includes a separate warm-reader, **fresh-text** timing check; cached head
timings must not be presented as end-to-end text latency.
Across all 400 cases, fresh-text Venn inference had p50 24.75 ms / p95 56.41 ms.
Jev request p50 was 157.15 ms zero-shot and 162.20 ms with retrieval, including network.
These are observed deployment timings, not matched-hardware architecture benchmarks.

**Validated:** real GPU embeddings; real linear and bounded residual training; real
Jev responses; offline bundled-reader inference; the Azure scoring entry point on local CPU;
44 focused tests; lint/format checks; dependency compatibility; Azure SDK job parsing.
**Not validated:** building the Azure container images or executing/provisioning Azure resources.
This account has no configured Azure workspace credentials, and its Docker socket is not accessible.

## 1. What decision are we learning?

Input: only the complaint narrative, limited to the first 4,000 characters.

Output: one of `bank_account`, `credit_card`, `debt_collection`, or `mortgage`.
The label definitions and question are in [configs/cfpb.json](configs/cfpb.json).
The reference label is the consumer-selected product in the original data. It is
not an independent adjudication of which product an expert would choose.

We intentionally do **not** use company response, issue, sub-issue, product metadata,
or eventual outcomes as predictive inputs. This is classification, not a claim about
which business action will improve an outcome.

### Why the archived download?

The live CFPB API no longer supplies narratives. The starter uses the
[official narrative archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/),
specifically November-December 2024: approximately 53 MB compressed / 348 MB CSV.
The URL and SHA-256 are pinned in the configuration.

The preparation stage:

1. Selects the declared products and nonempty narratives.
2. Applies the same text projection before any model sees a case.
3. Removes normalized duplicate/templates, keeping the earliest split; quarantines conflicting template labels.
4. Splits by receipt date: train before December 1, calibration December 1-14, test December 15 onward.
5. Selects deterministic balanced samples: 200 train, 50 calibration, 100 test per class.

This produced 800/200/400 rows. From the 24,913 matching source narratives,
2,177 repeated template rows and 684 conflicting-template rows were removed.
Template grouping normalizes case, whitespace, redaction lengths, and digits; it
does not identify every paraphrase, household, person, or related complaint.
The source-wide truncation count is recorded in the manifest.

Receipt-date ordering does not prove that every narrative/label was published and
available on that historical date. This is a chronological archive study, not a
fully point-in-time trading-style backtest.

## 2. What is trained?

```text
                  pinned EmbeddingGemma 2
raw text --------------------+--------------------> 768-dimensional vectors
                             |                               |
                          frozen                     cached for reuse
                                                             |
                +----------------+----------------+----------+----------+
                |                |                |                     |
           generic Venn      nearest cases    fresh linear         residual Venn
           described options  / label voting   family               family
```

For the recommended first specialist:

```text
z = normalize(reader(text))             # reader weights stay unchanged
logits = W @ z + b                      # learn W and b from train rows
probabilities = softmax(logits / T)     # fit T on calibration rows
```

With four classes, `W` has shape `(4, 768)`, with four biases. Venn chooses
regularization using grouped cross-validation **inside training rows**.
The test vectors and labels are never passed to `register_family`.
Venn's service still loads its base head bundle even when serving this linear family;
do not infer the complete runtime footprint from the small fitted matrix.

The exported linear family is a fixed-taxonomy classifier. Adding a new label
requires retraining, not merely editing the option description.
It has **no learned none-of-the-above output**: its `none` probability is zero.
An application needs a separately validated review/abstention policy.

The residual family retains Venn's generic head and learns residual scoring.
Its behavior and training exposure differ from the fresh linear path.
The initial residual verification was deliberately bounded to 3 folds / 6 epochs
(53.75% on the 400-case test); it is not evidence that the default 24-epoch recipe
is optimized or that added complexity helps.

Venn's published generic head lists CLINC, MASSIVE, BANKING77, DBpedia,
Yahoo Answers and AG News among its training sources. The fresh linear head does
not use those generic-head weights. The reader's and hosted API's pretraining
exposure remain unknown.

Venn marks these families `calibrated: false` because we intentionally provide no
test/report rows to its fitter. A temperature was fitted, but that is not
certification of calibration, OOD detection, or a production error guarantee.

Other Venn features, such as outcome-store policies, numeric regression and
multimodal workflows, are not demonstrated by this four-product classifier.
See the [upstream cookbook](https://markrussinovich.github.io/venn-vdm/cookbooks.html)
and [outcome API](https://markrussinovich.github.io/venn-vdm/outcome-api.html).
In particular, choosing actions from observed outcomes requires addressing
selection bias and missing counterfactuals; routing labels alone cannot validate it.

## 3. DGX Spark setup

Use Python 3.12. Do not install the unrelated package named `venn`.
All package changes stay inside this project's environment.

```bash
cd /home/sushant/Projects/decision-model-lab
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu130
.venv/bin/python -m pip install -e '.[dev]'
```

The environment already exists here. `requirements-spark.lock` records the actual
working packages, including the optional Azure SDK. To restore that environment:

```bash
.venv/bin/python -m pip install -r requirements-spark.lock \
  --extra-index-url https://download.pytorch.org/whl/cu130
.venv/bin/python -m pip install --no-deps -e .
```

The tested PyTorch wheel emits a GB10 capability-range warning, but actual CUDA
arithmetic, matrix operations, complete reader embeddings, and inference succeeded.
This is validation of this configuration, not a promise about every future wheel.
Azure's x86 GPU environment uses the corresponding CUDA 12.8 build instead;
do not apply the Spark-specific lock unchanged to that environment.

## 4. Public-data training recipe

These are **fresh-run** commands. The named outputs already exist on this machine;
inspect them, or choose new output directories when rerunning. Existing datasets,
embedding outputs and model bundles are not silently overwritten.

```bash
.venv/bin/venn-lab cfpb --output data/cfpb-demo
.venv/bin/venn-lab download-models

.venv/bin/venn-lab embed \
  --data data/cfpb-demo --output artifacts/cfpb-embeddings \
  --cache artifacts/embedding-cache.sqlite --device cuda --offline

.venv/bin/venn-lab train \
  --data data/cfpb-demo --embeddings artifacts/cfpb-embeddings \
  --output runs/cfpb-linear/model --form linear --offline

.venv/bin/venn-lab evaluate \
  --data data/cfpb-demo --embeddings artifacts/cfpb-embeddings \
  --model runs/cfpb-linear/model --output runs/cfpb-linear/evaluation
```

The embedding cache is resumable batch by batch. Its keys include the reader,
revision, Classification prompt, dtype and normalization. Equal vector width does
not make vectors from another model compatible. A changed task/row file or mutated
embedding artifact fails identity/checksum validation.

For a bounded residual run, change the output and use:

```bash
.venv/bin/venn-lab train \
  --data data/cfpb-demo --embeddings artifacts/cfpb-embeddings \
  --output runs/cfpb-residual/model --form residual \
  --folds 3 --max-epochs 6 --offline
```

The public Venn fitting service trains the head on CPU. The GPU accelerates the
reader, usually the more expensive part. No GPU is necessary to fit the small head.

## 5. Compare against Jev

Two conditions use identical, reproducibly preselected test IDs:

- **Jev zero-shot:** the new complaint, classification question and allowed
  label descriptions, with no labeled complaint examples.
- **Jev + three retrieved training examples:** the same inputs plus three
  similar historical training complaints and their known labels. This is
  retrieval-assisted, in-context classification, not fine-tuning Jev.

The frozen reader embeds the complaints. For each test complaint, the retriever
selects its three most similar **training** vectors and attaches their texts
and labels as `historical_examples`. The neighbors can differ for every query.
Jev still makes the final classification; this is not the separate 3-nearest-
neighbor baseline, which simply votes among the neighbors' labels.

Authored illustration, not actual CFPB records or an exact API payload:

```text
New complaint: "My card issuer charged an unexpected annual fee."

Retrieved training examples:
1. "An annual fee appeared on my credit card."       -> credit_card
2. "I was charged a fee after closing my card."      -> credit_card
3. "My checking account has a monthly service fee."  -> bank_account

Jev chooses a label for the NEW complaint from the four allowed products.
```

The new complaint's reference label is never included. Retrieval uses only
training examples, not calibration/test examples, and this project does not
update Jev's weights. In this experiment, neighbor selection was prepared
before the API calls, so the reported Jev latency excludes embedding/search.
Venn learns from the archive; Jev can retrieve from the same permitted archive.
This is a comparison of deployment strategies, **not identical adaptation budgets**.
The retrieved-example condition applies to CFPB only; the RCA Jev run below is
zero-shot and receives no retrieved examples.

API calls are opt-in, sequential, and bounded. Keys can come from `TYPESAFE_API_KEY`
or a local key file. Raw key files, quoted strings, and constant `API_KEY = "..."`
assignments are supported. Python credential files are **parsed, never executed**.
Never paste credentials into command arguments or commit them.

```bash
# Authenticated GET: discover model names, no decision request.
.venv/bin/venn-lab jev-models --key-file /absolute/path/to/key-file

# No network or billing: inspect requests.jsonl before executing.
.venv/bin/venn-lab jev \
  --data data/cfpb-demo --embeddings artifacts/cfpb-embeddings \
  --output runs/jev-full --model jev-latest --limit 400 --mode both

# Paid calls: 400 cases x two conditions = at most 800 requests, across all resumptions.
.venv/bin/venn-lab jev \
  --data data/cfpb-demo --embeddings artifacts/cfpb-embeddings \
  --output runs/jev-full --model jev-latest --limit 400 --mode both \
  --execute --allow-public-api --max-requests 800 \
  --key-file /absolute/path/to/key-file

.venv/bin/venn-lab evaluate \
  --data data/cfpb-demo --embeddings artifacts/cfpb-embeddings \
  --model runs/cfpb-linear/model --output runs/cfpb-linear/evaluation \
  --jev runs/jev-full --fresh-device cuda --fresh-limit 400
```

The current provider lists aliases rather than immutable names. Each successful
response records the resolved model, which was `jev-1.14.0` in this run.
Model aliases can change; saved results preserve what was actually observed.

Requests are journaled before transmission. Successful, failed, and uncertain
interrupted calls are not automatically repeated. Increasing `--max-requests`
authorizes only remaining, unattempted planned calls; it is a **total**, not per-run,
cap. Timeouts/errors may still incur provider charges. The adapter does not hide
API failures, synthesize scores, automatically retry, or include query labels.

Report accuracy, macro-F1, log loss, Brier score, calibration error, confidence
intervals, confusion matrices, and error-versus-coverage curves are saved as JSON.
The HTML shows successful-case API comparisons alongside explicit completion/error
counts. Per-case local predictions are saved without raw narratives.
The exact prepared public API payloads do contain narratives, so keep `runs/` local.

## 6. Export and serve

```bash
.venv/bin/venn-lab export \
  --model runs/cfpb-linear/model --output artifacts/cfpb-inference --bundle-reader

.venv/bin/venn-lab predict \
  --model artifacts/cfpb-inference --input examples/predict.json --device cuda

.venv/bin/venn-lab serve \
  --model artifacts/cfpb-inference --device cuda --host 127.0.0.1 --port 8000
```

From another terminal:

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"texts":["My credit card issuer charged an unexpected annual fee."]}'
```

Prediction defaults to offline loading. The inference bundle contains the frozen
reader snapshot, base head, fitted family, profile, label definitions, checksums and
training provenance. It does **not** contain the source rows, training embedding
matrix, nearest-neighbor memory, credential file or runtime cache.
The full reader snapshot is larger than the text-only runtime weights.
Changing/removing a sealed model file fails checksum validation.

Without `--bundle-reader`, another machine must already have the pinned reader cached.
Exports contain learned information, label definitions and training-vector hashes:
they are **not anonymized artifacts** just because raw training text is absent.
The local HTTP server has no application authentication; keep it on loopback.
Use authenticated infrastructure rather than exposing it directly to the network.

## 7. Replace CFPB with your private dataset

Download/cache the public models **before** entering an offline environment.
Create a task file based on [examples/private-task.json](examples/private-task.json).

CSV columns or JSONL fields:

```json
{"id":"case-a","text":"I cannot sign in","label":"access","split":"train","group_id":"entity-a"}
{"id":"case-b","text":"The latest invoice is incorrect","label":"billing","split":"test","group_id":"entity-b"}
```

These two rows only illustrate the contract; they are not enough to train.
Each label needs at least five distinct training examples and must be represented
in calibration and test. Use opaque IDs, not customer names or contact details.
For cross-validation, keep enough independent training groups per class to support
the requested fold count.

Supply either:

- explicit `train` / `calibration` / `test` on every row; or
- ISO `date` values and both `train_before` / `test_from` in the task configuration.

`group_id` keeps related entities together through the split and grouped
cross-validation. Explicit groups crossing splits, exact duplicates crossing
private splits, inconsistent IDs, unknown labels, and conflicting duplicate labels
are rejected rather than silently relabeled or moved. Repair the input split first.
Private tasks default to `deduplication: "exact"` so amounts, capitalization and
other decision-relevant differences are preserved. Opt into `"templates"` only
when normalizing digits/redactions is appropriate; related templates will then
also be rejected across private splits. This grouping changes deduplication,
not the actual text given to the reader.
All extra input fields are discarded; put only decision-time facts in `text`.
If dates are supplied alongside temporal cutoffs, explicit splits must agree.

```bash
.venv/bin/venn-lab prepare \
  --input /absolute/private/cases.jsonl --task /absolute/private/task.json \
  --output private/prepared

HF_HUB_OFFLINE=1 .venv/bin/venn-lab embed \
  --data private/prepared --output private/embeddings \
  --cache private/cache.sqlite --device cuda --offline

HF_HUB_OFFLINE=1 .venv/bin/venn-lab train \
  --data private/prepared --embeddings private/embeddings \
  --output private/model --form linear --offline

.venv/bin/venn-lab evaluate \
  --data private/prepared --embeddings private/embeddings \
  --model private/model --output private/evaluation
```

**Private imports are always `local-only`.** The Jev and Azure transfer commands
refuse them, even if an execution flag is supplied. This deliberately prevents
accidental transmission. There is no "pretend private data is public" CLI switch.
Approved private Azure execution would need a separate governance change, explicit
authorization, and your workspace/network/storage controls; the public demo is not
a claim of confidential-computing or private-network compliance.

Treat narratives, vectors, caches, predictions, heads and reports as sensitive.
Embeddings are not anonymization. Filesystem access, encryption, retention,
permissions, backups and any deployment authorization remain your responsibility.

## 8. Optional Azure training and inference

The same reader/head pipeline can run in an Azure ML command job. The GPU option
accelerates embedding; the small head still fits on CPU. Use an existing compute
cluster. Nothing is provisioned merely by rendering the plan.

```bash
.venv/bin/python -m pip install -e '.[azure]'

# Offline plan, no authentication or upload.
.venv/bin/venn-lab azure-job \
  --data data/cfpb-demo --compute YOUR_EXISTING_CLUSTER \
  --gpu --output runs/azure-training.json
```

For execution, authenticate through an Azure identity supported by
`DefaultAzureCredential` (for example Azure CLI login, managed identity, or a
service principal configured outside source control). Then explicitly provide:

```bash
.venv/bin/venn-lab azure-job \
  --data data/cfpb-demo --compute YOUR_EXISTING_CLUSTER \
  --gpu --output runs/azure-training.json \
  --subscription YOUR_SUBSCRIPTION --resource-group YOUR_GROUP --workspace YOUR_WORKSPACE \
  --execute --allow-public-cloud
```

Omit `--gpu` for the CPU environment. The command uploads the prepared **public**
dataset and stages only application Python files, the package manifest, scoring
entry point and environment definitions. It does not upload the workspace root,
adjacent `key.py`, arbitrary CSV files, caches, or training runs as code.
SDK plans are validated locally; remote image availability, compute/driver
compatibility, network access, quotas and actual job execution still require Azure validation.
Base images use version tags; transitive environment packages are not a
cross-platform bit-for-bit lock.

For a new authenticated managed online endpoint, first export with `--bundle-reader`.
Use an instance SKU available in your region/workspace:

```bash
# Plan only.
.venv/bin/venn-lab azure-deploy \
  --model artifacts/cfpb-inference --endpoint YOUR_NEW_ENDPOINT \
  --instance-type YOUR_CPU_SKU --output runs/azure-deployment.json

# Actual billable deployment and a public authored smoke request.
.venv/bin/venn-lab azure-deploy \
  --model artifacts/cfpb-inference --endpoint YOUR_NEW_ENDPOINT \
  --instance-type YOUR_CPU_SKU --output runs/azure-deployment.json \
  --subscription YOUR_SUBSCRIPTION --resource-group YOUR_GROUP --workspace YOUR_WORKSPACE \
  --execute --allow-public-cloud
```

Deployment refuses an existing endpoint rather than changing live traffic.
It uses the same inference bundle and `azure/score.py`, with offline reader loading.
If deployment fails partway, resources might still exist and incur charges.
After actual cloud use, delete the named endpoint and manage compute using your
Azure workspace/portal or approved operational tooling. No Azure resources were
created during this local implementation.

References: [Azure command jobs](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-train-model?view=azureml-api-2),
[online deployment](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-deploy-online-endpoints?view=azureml-api-2).

## 9. RCAEval: component + fault diagnosis

This is a **separate experiment**, not a reuse of the complaints classifier.
The source is [RCAEval RE2](https://huggingface.co/datasets/phamquiluan/RCAEval):
270 injected-failure incidents, pinned to a dataset revision in
[configs/rcaeval.json](configs/rcaeval.json). The dataset card declares MIT.

The split is fixed before modeling:

| Split | Incidents | Systems |
|---|---:|---|
| Train | 120 | Online Boutique + Sock Shop, repetitions 1 and 2 |
| Calibration | 60 | Same systems, repetition 3 |
| Test | 90 | All Train Ticket cases; unseen system and service names |

Predict **both the root-cause component and fault family**: CPU, memory, disk I/O,
network delay, packet loss, or socket exhaustion. The metrics answer different questions:

| Metric | What must match for an incident to count as correct? |
|---|---|
| Component correct / component accuracy | **Where?** The right component, even if the fault family is wrong. |
| Fault correct / fault-family accuracy | **What?** The right fault family, even if the component is wrong. |
| Both correct / strict joint accuracy | **Where and what?** Both must be right on the same incident. |

For example, if the actual fault is packet loss in `c012`, predicting CPU stress
in `c012` earns component credit but not fault or joint credit. Predicting packet
loss in `c013` earns fault credit but not component or joint credit. Only `c012`
plus packet loss earns joint credit.

Thus Venn's 45 component hits and 5 joint hits mean only **5 of those 45** also
identified the fault family; the other 40 had the right location but wrong
fault type. Joint hits are a subset, not an additional count or an average.
We also report completion counts and median/p95 latency.
Failed and uncertain predictions count as incorrect in the full test denominator.
Unattempted cases make a run **pending**: its partial score is not ranked against completed runs.
JSON includes incident-bootstrap uncertainty for joint accuracy.
Repeated fault/service configurations can make those intervals optimistic.
Every incident contains one injected fault. The candidate label `not_root` is not
an incident-level healthy/OOD detector; abstention and unseen fault families are not tested.

### Dataset location and downloading the full experiment

The prepared dataset is **`data/rcaeval-re2/`**, relative to this project.
On this Spark its absolute path is `/home/sushant/Projects/decision-model-lab/data/rcaeval-re2/`.

| File | Contents |
|---|---|
| `cases.jsonl` | Evidence and split assignments for all 270 RE2 incidents |
| `answers.jsonl` | Ground-truth component and fault labels, separate from model inputs |
| `manifest.json` | Source revision, experiment configuration and prepared-file checksums |
| `source-lock.json` | Original telemetry file references and SHA-256 hashes |

The four prepared RE2 files (about 8.6 MiB) are allowlisted for Git and should be included
in the commit. If they are present in your clone, **skip preparation**.
You do **not** need to download the raw dataset manually. If prepared files are absent,
after installing the RCA dependencies, run:

```bash
.venv/bin/venn-lab rca-run prepare
```

This downloads the pinned source index and **all telemetry files needed for all 270
RE2 incidents** from Hugging Face into its local cache, then creates the prepared files.
The [config-driven workflow below](#run-the-rca-workflow-from-config) covers installation,
fitting, paid API evaluation and reporting end to end. Preparation refuses existing output.
The approximately 2.44 GiB of cached raw RCA telemetry remains outside version control.

**"Full" here means the complete RE2 experiment, not the entire upstream RCAEval
collection.** All 270 incidents participate in the fixed 120/60/90 split; evaluation
uses all 90 held-out incidents, not the training/calibration rows. Other RCAEval suites
are not supported by this adapter: changing `suite` alone will be rejected. Extending
to them requires auditing their evidence/schema and defining a new split and budget.

### What every method sees

A deterministic extractor creates per-component, rounded numeric summaries from
**metrics and trace timing**. Logs are not inputs in this version. All methods use
the same numeric observations: relative median/tail changes, log ratios, availability
indicators and context maxima. The feature definitions are in `rca_data.py`; GPT/Jev
receive those definitions too. No LLM-generated summaries or answer-conditioned
candidate selection are used.

Each incident uses five minutes before and five minutes after the **known injection
time**. This is deliberately an oracle-anchored, retrospective diagnosis experiment,
not alert detection or a claim that the injection time would be available operationally.
Trace self duration is a bounded approximation subtracting summed child durations;
overlapping child spans are not interval-unioned.
Trace durations are microseconds. Spans crossing the baseline boundary or completing
after the observation cutoff are excluded; their completed durations would otherwise
introduce future information.

Component names become per-incident shuffled opaque IDs. Raw case paths, the case index,
fault labels, injection metadata and resolution text are absent from API payloads.
Separate answer files are used only for supervised fitting/scoring. All candidates
derived from the metric schema are eligible, not just the five injected service names.

- **Venn:** frozen pinned reader, one fresh seven-class candidate head: six fault
  families plus `not_root`. Cross-validation groups every candidate from an incident
  together. Train fits weights; calibration fits temperature; test never enters fitting.
- **Trees:** one fixed-hyperparameter histogram gradient-boosted classifier on the
  same candidate/context numeric features; balanced class weights; train rows only.
- **Both local methods:** choose the highest fault-class probability across all
  candidate/fault pairs. They can identify previously unseen component IDs.
- **GPT/Jev:** zero-shot diagnosis of the complete incident evidence, with the same
  component candidates and fault definitions. No retrieval or investigative tools.
  GPT uses strict JSON schema; Jev answers component and fault questions in one request.

These are different aggregation/learning strategies over the same extracted facts.
The summaries are lossy; missing or observationally ambiguous evidence cannot be
repaired by interpreting a model's confidence as causal proof. Calibration repeats
training fault/service combinations; only the test split holds out an entire system.
There are **270 incidents**, not thousands of independent candidate examples.

### Original RCA results on this Spark

| Method | Completed | Component correct | Fault correct | Both correct | Median / p95 response |
|---|---:|---:|---:|---:|---:|
| Trained Venn candidate head | 90/90 | 45 (50.0%) | 17 (18.9%) | 5 (5.6%) | 1,414.66 / 1,455.43 ms |
| Numeric features + boosted trees | 90/90 | 68 (75.6%) | 52 (57.8%) | 43 (47.8%) | 4.45 / 6.97 ms |
| Jev zero-shot (`jev-1.14.0`) | 90/90 | 71 (78.9%) | 30 (33.3%) | 26 (28.9%) | 296.74 / 402.94 ms |
| GPT (`gpt-5.6-sol`) | 39/90 | pending | pending | pending | 4,357.91 / 20,452.77 ms, successful subset only |

[HTML report](runs/rcaeval/evaluation/report.html) /
[metrics and provenance](runs/rcaeval/evaluation/metrics.json).
For the tree model, 43/90 joint hits means 47.8% joint accuracy, with a 95%
bootstrap CI of 37.8%-58.9%. That interval expresses sampling uncertainty around
the joint score; it is not another accuracy score or a per-prediction confidence.

**Trees win joint diagnosis in the original non-Azure comparison; Venn does not.** Jev has the highest
observed component localization accuracy among the completed methods. The Venn pipeline
generalizes poorly here; this does not isolate whether the embedding, imbalance, or
aggregation is responsible. No hyperparameters were changed after inspecting test scores.
Venn fit took 4.58 seconds; trees 1.15 seconds, excluding embeddings.

Trees run on CPU. Venn times include fresh warm-GPU embedding of **all 68-69 candidates
per incident**, then head scoring. Local times exclude raw telemetry preparation, startup
and HTTP serving. Hosted times include network/provider processing, exclude client pacing,
and are not a matched-hardware comparison. GPT's partial timing is not a paired 90-case result.

The original OpenAI account stopped on **insufficient billing quota**, not just pacing.
No further calls to that account are needed. Original non-Azure RCA accounting is **238 recorded attempts**
(including one uncertain interrupted call):
105 in a discarded temporal-boundary pilot, plus 133 on corrected evidence
(90 successful Jev, 39 successful GPT, four GPT HTTP-429 attempts).
The pilot is preserved for audit but excluded from all scores; the extractor was corrected
to exclude unfinished spans before retraining and the final run. This remains within the
original 300-attempt ceiling. The 90-attempt Azure baseline is a **separate additional
budget**, not 90 remaining calls under that ceiling.

### Cost and credit observations

**User-reported account credits, as of December 1, 2026:** a **$5 Jev top-up still has
credit remaining**, while **$10 of GPT-5.6/OpenAI credit has been exhausted**.
These are account-level observations, not measured prices for the 90 scored incidents.
We have not retrieved a billing export or the exact Jev remaining balance, so we cannot
honestly label "$5" as Jev spend or divide "$10" by the 39 final GPT results to obtain
an incident price. Pilot calls also consumed resources.

The original non-Azure journals provide the following recorded RCA usage:

| Cohort | Provider | Attempts | Successful calls | Input tokens | Output tokens |
|---|---|---:|---:|---:|---:|
| Corrected evidence, current comparison | Jev | 90 | 90 | 2,141,486 | 68,090 |
| Corrected evidence, partial GPT | GPT-5.6 | 43 | 39 | 610,856 | 24,189 |
| Discarded boundary pilot | Jev | 52 | 52 | 1,233,716 | 39,342 |
| Discarded boundary pilot | GPT-5.6 | 53 | 52 | 813,121 | 22,426 |
| **Original RCA activity, including pilot** | **Jev** | **142** | **142** | **3,375,202** | **107,432** |
| **Original RCA activity, including pilot** | **GPT-5.6** | **96** | **91** | **1,423,977** | **46,615** |

GPT's 96 attempts include four final HTTP-429 errors and one uncertain interrupted pilot
call. Token totals include only usage reported in journaled responses; unreported usage
from an interrupted/error call is unknown. They are not a complete billing ledger.
The earlier CFPB comparison separately completed **800 Jev calls**
(1,009,347 input / 41,983 output tokens). Across those CFPB and RCA journals, Jev has
**942 successful calls**, not just the 90 in this comparison. This is usage context,
not attribution of an account's whole credit balance to this project.

The generated HTML/JSON report now includes selected-run attempts and token totals;
**USD consumed remains unknown**, rather than a fabricated estimate. Provider rates,
cached-input discounts, reasoning-token billing, taxes and other account activity need
verification before calculating dollars per case or per correct diagnosis.
Venn and trees issue no hosted inference calls, but Spark hardware/electricity and any
future Azure compute charges are **not costed**, not assumed free.

### Run the RCA workflow from config

Run commands from this project's root. Settings live in JSON, not long argument lists:

| File | Purpose |
|---|---|
| [configs/rcaeval.json](configs/rcaeval.json) | Pinned dataset, windows, split, default model settings |
| [configs/rcaeval-run.json](configs/rcaeval-run.json) | Local paths/device, Jev budget, reporting, optional Azure ML modeling |
| [configs/rcaeval-azure-gpt.json](configs/rcaeval-azure-gpt.json) | Your Azure endpoint/deployment, GPT settings/budget, combined report |
| [configs/rcaeval-azure-decision.json](configs/rcaeval-azure-decision.json) | Native Azure Decision-1.1, separate 90-attempt budget, five-way report |

Each workflow section maps to a stage (`prepare`, `fit`, `api`, `report`, `azure-job`).
`plan` uses the `api` section without sending requests. Omitted options retain CLI defaults.
Paths are relative to the **working directory**, not the config file. Copy a workflow JSON
and pass `--config path/to/my-run.json` to use different paths or devices.
Thread counts default to four unless already set in the environment.
Execution/transfer consent deliberately stays on the command line; it cannot be enabled
inside a config. API keys/tokens must never be embedded in these files.

**Moving to another machine through Git:** commit the allowlisted public benchmark records
alongside the code/configs. Unlike weights and caches, results should be retained.
The ignore rules now permit:

- The four prepared public files in `data/rcaeval-re2/`.
- `runs/rcaeval/models/modeling.json` and `local-predictions.jsonl`, without model weights.
- Plans, request journals, sanitized results and execution summaries in
  `runs/rcaeval/api/`, `start-window-api/` and the future `azure-gpt/` run. The discarded
  pilot is retained for audit only, not scoring.
- `report.html`, `metrics.json` and `predictions.jsonl` in the current/future RCA report
  directories and both CFPB evaluation directories, plus the completed CFPB Jev result ledger.

Arbitrary other files/runs are **not** automatically included. Never place private data
or credentials in these public benchmark paths. Review changes before committing.
Create a fresh virtual environment on the destination using the setup instructions;
do not copy this machine's environment or credential files.
Once the allowlisted files are committed, a clone has everything needed to run Azure GPT
and regenerate the comparison without retraining, downloading model weights or rerunning
Jev. Install the package with `.[rca,azure]`, then follow the Azure GPT section below.
After the run, review and commit `runs/rcaeval/azure-gpt/` and
`runs/rcaeval/evaluation-azure/`; pushing and pulling those commits will carry the results
back here. Keep the existing baseline and discarded-pilot records unchanged.

**Preparation, fitting and all 90 Jev calls are already complete.**
To inspect the retained results after installing the package, only run:

```bash
.venv/bin/venn-lab rca-run report
```

**To reproduce from raw telemetry instead**, first follow
[DGX Spark setup](#3-dgx-spark-setup). Copy `configs/rcaeval-run.json` to
`configs/my-reproduction.json` and choose new prepared/model/API/report paths in that file,
updating downstream `data`, `modeling` and `api` inputs consistently. New experiment
directories remain ignored until separately reviewed and allowlisted.
Then run:

```bash
.venv/bin/python -m pip install -e '.[rca,azure]'
.venv/bin/venn-lab download-models
.venv/bin/venn-lab rca-run prepare --config configs/my-reproduction.json
.venv/bin/venn-lab rca-run fit --config configs/my-reproduction.json
.venv/bin/venn-lab rca-run plan --config configs/my-reproduction.json
```

Preparation downloads public raw telemetry and records source SHA-256s. It refuses to
overwrite existing output: skip `prepare` on this machine. `download-models` needs access
to the pinned Hugging Face models; `fit` then uses them offline. Set `fit.device` to `cpu`
on machines without CUDA, or `fit.offline` to `false` to permit model downloads during fitting.
Modeling can resume the same identity-checked experiment. Use new output paths for changed
data/configuration. Only load trusted tree artifacts (`joblib`), never downloaded pickles.

The default workflow intentionally executes **Jev only**, leaving the incomplete original
GPT cohort alone. Only if intentionally making a fresh Jev comparison, set
`api.jev_key_file` in your reproduction config to a local credential-file
path, or set `TYPESAFE_API_KEY` outside source control. The file is parsed, never executed.
Then explicitly authorize the paid public-data calls and build the report:

```bash
.venv/bin/venn-lab rca-run api --config configs/my-reproduction.json \
  --execute --allow-public-api
.venv/bin/venn-lab rca-run report --config configs/my-reproduction.json
```

The non-Azure plan contains 180 logical requests (90 per provider), even when execution
selects only Jev. `max_requests` is a **total attempt ceiling for that output directory
across resumptions**, not a fresh allowance each invocation. The default 180 also covers
the 133 attempts already journaled here. It does not automatically retry the failed GPT.
Jev resolves `jev-latest` to a recorded version. A fresh direct-OpenAI run is possible by
setting `api.providers` to `both` or `gpt`, `api.gpt_model` to the chosen model,
`api.openai_key_file` to a local file (or using `OPENAI_API_KEY`), and a **new output path**.
Do not use the exhausted original account for this handoff.

### Finish GPT through your Azure endpoint and Entra

This uses your **existing Azure OpenAI/Foundry v1 Responses deployment**, not an Azure ML
online endpoint or a new provisioned service. It needs JSON-schema structured output;
choose a GPT-5.x deployment supporting the configured reasoning effort. Your identity
needs `Cognitive Services OpenAI User` or equivalent inference permission on the resource;
subscription Reader alone is insufficient. Install the optional extra above and
[Azure CLI](https://learn.microsoft.com/en-us/cli/azure/install-azure-cli) if absent.

Edit **`configs/rcaeval-azure-gpt.json`**:

| `api` setting | What to set |
|---|---|
| `azure_endpoint` | `https://your-resource.openai.azure.com` or `https://your-resource.services.ai.azure.com`, optionally ending `/openai/v1/` |
| `gpt_model` | **Your deployment name**, not necessarily its catalog model ID |
| `reasoning_effort` | Default `high`; use a supported effort, or `omit` for a non-reasoning model |
| `max_output_tokens` | Default 8192; adjust only before creating the plan |
| `max_requests` | Default 90 total attempts for this new run |

Keep the default new output path `runs/rcaeval/azure-gpt`, or update both `api.output`
and `report.gpt_api` together. The original prepared data, Venn and trees stay unchanged.
**Run all 90 GPT cases afresh**: filling only the missing 51 with another model would mix
incomparable cohorts. The report never merges the original 39 with Azure predictions.

```bash
az login
az account set --subscription YOUR_SUBSCRIPTION

# No model call: inspect plan.json and requests.jsonl before authorizing billing.
.venv/bin/venn-lab rca-run plan --config configs/rcaeval-azure-gpt.json

# Paid: up to 90 new Azure requests.
.venv/bin/venn-lab rca-run api --config configs/rcaeval-azure-gpt.json \
  --execute --allow-public-api
```

Authentication uses `DefaultAzureCredential` with scope `https://ai.azure.com/.default`.
It supports CLI login, managed identity or a separately configured workload identity;
ensure the chosen identity has the inference role. No OpenAI/Jev key is read for this run.
Tokens are refreshed through the credential, never saved to plans/journals, and are not
forwarded through HTTP redirects. Only the documented public Azure host suffixes above
are accepted; custom gateways and sovereign-cloud endpoints are not implemented.
**Azure GPT results, December 1, 2026:** the retained run used Azure CLI Entra login
 and deployment/resolved model `gpt-5.6-sol`,
with `high` reasoning and an 8192-token output limit. All 90 test incidents were attempted:
89 responses succeeded and one connection closed without a response (`RemoteDisconnected`).
That request was not replayed; its outcome and any unreported usage remain unknown.
It counts as incorrect in the full 90-incident denominator, so this is not a failure-free run.

| Method | Successful responses | Component correct | Fault correct | Both correct | Median / p95 response |
|---|---:|---:|---:|---:|---:|
| Azure GPT (`gpt-5.6-sol`) | 89/90 | 78 (86.7%) | 46 (51.1%) | 45 (50.0%) | 7,836.09 / 24,865.00 ms |

[Azure comparison HTML](runs/rcaeval/evaluation-azure/report.html) /
[metrics and provenance](runs/rcaeval/evaluation-azure/metrics.json) /
[execution accounting](runs/rcaeval/azure-gpt/execution.json).
The comparison reuses the unchanged Venn, tree and Jev predictions; it does not merge
the original 39 GPT responses into the Azure cohort. Azure GPT has two more observed
joint hits than trees (45 versus 43); this small difference does not establish a reliable
accuracy advantage. Its incident-bootstrap joint-accuracy interval is 38.9%-60.0%.
Latency covers the 89 successful responses only, including network/provider processing
and excluding client pacing. Reported usage is 1,394,090 input and 45,430 output tokens;
the disconnected attempt has no reported usage. Azure dollar spend is not measured.

**After GPT finishes**, inspect `runs/rcaeval/azure-gpt/execution.json`: for a clean run,
`planned` and `successful` should both be 90 and `failed_or_uncertain` should be zero.
Then regenerate the comparison using the Azure workflow's report section:

```bash
.venv/bin/venn-lab rca-run report --config configs/rcaeval-azure-gpt.json
```

Open **`runs/rcaeval/evaluation-azure/report.html`**. Its `metrics.json` and
`predictions.jsonl` pair the selected Azure cohorts with the existing full Jev
and local results. Use `configs/rcaeval-azure-decision.json` for the five-way report:
the GPT-only config omits `decision_api` and produces four methods at the same output
path. The provider journals remain separate.
There is **no need to rerun preparation, embeddings, training, or Jev**. Data/test-ID
fingerprints are checked; a GPT run with multiple resolved model IDs is rejected.
Endpoint/deployment changes need a new plan/output directory. Hosted results and timing
are not bitwise reproducible; input plans, resolved versions and local artifacts are recorded.

### Azure Decision-1.1: same Jev questions, separate cohort

**Retained results, December 1, 2026:** deployment `Decision-1.1` resolved to
`microsoft-decision-1.1`. It received the same 90 held-out incidents, numeric evidence,
candidate order, fault definitions and two choice questions as Jev. Only the request's
model name changed. No training, retrieval, raw-data download, or new GPT/Jev inference
was needed. This matches the request contract, not the models' weights or hardware.

| Method | Successful responses | Component correct | Fault correct | Both correct | Median / p95 response |
|---|---:|---:|---:|---:|---:|
| Trained Venn candidate head | 90/90 | 45 (50.0%) | 17 (18.9%) | 5 (5.6%) | 1,414.66 / 1,455.43 ms |
| Numeric features + boosted trees | 90/90 | 68 (75.6%) | 52 (57.8%) | 43 (47.8%) | 4.45 / 6.97 ms |
| Jev zero-shot (`jev-1.14.0`) | 90/90 | 71 (78.9%) | 30 (33.3%) | 26 (28.9%) | 296.74 / 402.94 ms |
| Azure GPT (`gpt-5.6-sol`) | 89/90 | 78 (86.7%) | 46 (51.1%) | 45 (50.0%) | 7,836.09 / 24,865.00 ms |
| Azure Decision-1.1 (`microsoft-decision-1.1`) | 89/90 | 69 (76.7%) | 28 (31.1%) | 23 (25.6%) | 1,019.75 / 2,313.23 ms |

[Five-way comparison HTML](runs/rcaeval/evaluation-azure/report.html) /
[metrics and provenance](runs/rcaeval/evaluation-azure/metrics.json) /
[Decision execution accounting](runs/rcaeval/azure-decision/execution.json).
All scores use the full 90-incident denominator. Decision used **90 attempts**:
89 succeeded and one ended with `RemoteDisconnected`. The disconnected request was
preserved, counted incorrect, and never replayed; its provider-side outcome and any
unreported usage are unknown. The earlier Azure GPT cohort separately has one failed
request. Neither cohort is failure-free, and their results are not merged.

Decision's joint accuracy was 23/90 (25.6%), with an incident-bootstrap 95% interval
of 16.7%-34.4%. Jev had three more observed joint hits; this small difference alone
does not establish a reliable accuracy advantage. Median/p95 latency uses the 89
successful Decision responses and includes network, provider processing and per-request
Entra token acquisition, but excludes startup and any client pacing. These are observed
deployment timings, not matched-hardware model benchmarks. Reported Decision usage was
**2,745,763 input and 178 output tokens**; token counts are provider-specific, and USD
spend is not measured. The other four methods' retained predictions and timings are unchanged.

The native route is **`/providers/microsoft/v1/systemone`**, not GPT's Responses API.
`api.azure_endpoint` accepts the resource URL or its `/openai/v1` base; the adapter
validates the host and derives the native route. Authentication uses the existing Entra
login with scope **`https://cognitiveservices.azure.com/.default`**. No API key is read,
tokens are not persisted, and redirects are refused. GPT-specific reasoning and output-token
options are rejected for Decision rather than silently ignored.

Regenerate the retained five-way report without model calls:

```bash
.venv/bin/venn-lab rca-run report --config configs/rcaeval-azure-decision.json
```

For a **new paid Decision cohort**, copy the config and choose fresh `api.output`,
`report.decision_api` and `report.output` paths. Keep the existing `report.api`,
`report.gpt_api` and `report.modeling` inputs to reuse the other methods. Then run:

```bash
AZURE_TOKEN_CREDENTIALS=AzureCliCredential .venv/bin/venn-lab rca-run plan \
  --config configs/my-decision-run.json
AZURE_TOKEN_CREDENTIALS=AzureCliCredential .venv/bin/venn-lab rca-run api \
  --config configs/my-decision-run.json --execute --allow-public-api
.venv/bin/venn-lab rca-run report --config configs/my-decision-run.json
```

The 90-attempt cap is cumulative for that Decision run directory, not per invocation.
The separate prepared data, plan fingerprints, request/resolved model names, journals,
usage, confidence interval, completion/error counts and p50/p95 are retained in Git-allowlisted
public benchmark paths. Private files and credentials remain excluded.
See [Microsoft's Decision-1.1 API documentation](https://learn.microsoft.com/azure/foundry/foundry-models/how-to/use-foundry-models-microsoft-decision).

### Resume and troubleshoot

Run the same `api` command with the same config/output to resume. Successes and uncertain
interrupted calls are never automatically repeated. Execution stops at the first new error;
inspect `execution.json` and the sanitized `results.jsonl` before proceeding. No raw provider
error body or credential is saved. Entra token acquisition is checked before reserving a call.
An interrupted request's `started` entry remains uncertain; do not delete it to force replay.

For a **transient HTTP 429**, wait for the provider limit to reset, set
`api.retry_rate_limits` to `true`, and raise `api.max_requests` by an explicitly approved
retry allowance. Then rerun the same command. Every retry is a separate counted attempt.
An identified `insufficient_quota` is not retried; replenish credits or use a new host/model
with a fresh cohort. Errors other than 429 are not replayed automatically. For a wrong
endpoint/deployment or unsupported parameters, correct the settings and use a new output
directory; preserve the old journal and account for its attempts.
The cap is per run directory, not global across experiments. Ten-second GPT pacing is
configurable via `min_openai_interval` and is excluded from response latency.
Incomplete runs remain visibly pending in HTML; JSON retains full-denominator lower bounds
for auditing, not completed-run accuracy claims.

### Optional Azure ML modeling without provider credentials

Azure GPT inference above and Azure ML training are independent. To move **local modeling**
to Azure, edit the `azure-job` section of `configs/rcaeval-run.json`: existing compute
cluster, subscription, resource group and workspace. Set `gpu` to `false` for CPU and choose
a different `output` spec path when keeping both CPU/GPU plans.

```bash
# Dry-run: stage allowlisted public inputs/code, no cloud calls or provisioning.
.venv/bin/venn-lab rca-run azure-job

# Explicit billable submission after inspecting the job spec.
.venv/bin/venn-lab rca-run azure-job --execute --allow-public-cloud
```

The job runs the same `rca-fit` and local `rca-evaluate`, downloading pinned reader/head
assets. Only prepared public files and application code are staged, not raw telemetry,
credentials or the workspace root. Inputs are read-only; Azure's `modeling` output contains
`models/` and `evaluation/`. To compare its models with hosted results locally, download that
output and point `report.modeling` at its `models/` directory, keeping the same prepared data.
CPU/GPU specs are SDK-validated locally; container builds, compute compatibility and actual
cloud execution are not yet validated. The private-data transfer prohibition remains unchanged.

Azure references: [v1 API, host formats, Entra scope and role](https://learn.microsoft.com/en-us/azure/foundry/openai/api-version-lifecycle),
[Responses API](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/responses).

## 10. Development and interpretation

```bash
.venv/bin/ruff check src tests azure/score.py
.venv/bin/ruff format --check src tests azure/score.py
.venv/bin/python -m pytest -q
.venv/bin/python -m pip check
```

Tests use authored vectors and an authored head bundle, not downloaded model quality
as an assertion. They exercise actual upstream linear/residual fitting, export/reload,
data leakage rejection, cache identity, private-transfer refusal, API budgets,
interrupted-call handling, response validation, metrics and optional Azure SDK schemas.

Do not select a production threshold from the test curves. Choose policy on a
separate development/calibration process, freeze it, and evaluate on fresh cases.
The balanced class mix affects probabilities; recalibrate and evaluate on your
deployment mix. Revisit the representation if exact amounts, negation, exceptions,
long evidence or changing policies drive errors.

**The useful takeaway is not "Venn beats decision APIs."** This run shows a working,
inexpensive local specialization path; a strong simple baseline; and a hosted model
that did better on the small matched API slice. Your private task should determine
which trade-off earns its complexity.
