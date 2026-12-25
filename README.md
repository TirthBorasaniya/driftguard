# DriftGuard: Real-Time Drift Detection Pipeline

DriftGuard is a streaming network intrusion detection service. It scores network flows from Kafka
in real time, monitors input drift, prediction drift, and performance drift, retrains
asynchronously when drift is confirmed, and promotes a new model only after it beats the current
model on live traffic in shadow mode and survives a canary stage. Every model change is reversible
with one command. It runs on two datasets that exercise two kinds of drift: CICIDS2017 (DistriNet
improved release), where new attack families appear on later days (abrupt drift), and Kyoto 2006+
(AnoShift subsets), which shifts naturally over ten years (gradual drift).

<!-- results:headline:start -->
## Headline results

| Guarantee | Measured result | Evidence |
|---|---|---|
| Named cause of a break and time to a useful action, injected breaks | Cause of 86% of 360 breaks named rightly; mean days to a useful action on the 264 harmful ones (30 if none): 10.7 with the segment hold, 19.1 without | `results/e7_injected_breaks.json` |
<!-- results:headline:end -->

## Architecture

```mermaid
flowchart LR
  subgraph Sources
    R[Replay producer] -->|flows.ds.v1| K[(Kafka)]
    R -->|labels.ds.v1, delayed| K
  end
  K --> C[Scoring consumer]
  C -->|online features| FS[(Redis / Feast online)]
  C -->|predictions.v1| K
  C -->|malformed| DLQ[(flows.dlq)]
  C -->|POST /score| S[Serving router: champion, challenger shadow, canary]
  K --> M[Monitor]
  M -->|drift.events| K
  K --> O[Retrain orchestrator]
  O -->|run_deployment timeout=0| P[Prefect server + worker]
  P --> T[Training flow: window build, GX validation, train, evaluate]
  T --> ML[(MLflow registry: aliases)]
  ML --> S
  S --> PR[Prometheus] --> G[Grafana]
  C --> PR
  M --> PR
  O --> PR
```

| Service | Role | Port |
|---|---|---|
| `kafka` | Event log (KRaft) | 9092 |
| `schema-registry` | Avro subjects, compatibility BACKWARD | 8081 |
| `redis` | Feast online store, idempotency keys, window state, rollout flags | 6379 |
| `producer` | Replay with event-time order, delayed labels, duplicate injection | n/a |
| `consumer` | Validation, dedup, stream features, scoring call, prediction log | 9101 |
| `serving` | ONNX Runtime router: champion, challenger shadow, canary split | 8001 |
| `monitor` | Windowed drift signals and the decision policy | 9102 |
| `orchestrator` | Debounced retraining triggers and the rollout controller | 9103 |
| `prefect-server`, `prefect-worker` | Retraining runs | 4200 |
| `mlflow` | Tracking and the model registry with aliases | 5000 |
| `prometheus`, `grafana` | Metrics, alerts, dashboards as code | 9090, 3000 |

**Why each service exists.** Kafka is the durable log that decouples producers, scoring, and
monitoring, and lets a crashed consumer resume without loss. The Schema Registry makes the Avro
contracts explicit and enforces backward compatibility. Redis holds everything that needs
low-latency shared state: the Feast online store, idempotency keys that turn at-least-once delivery
into effectively-once scoring, the sliding-window state of the stream features, and the rollout and
pause flags. The consumer scores but never trains, so ingestion stays fast. The serving router owns
model loading by MLflow alias, so promotion and rollback are alias moves, not deployments. The
monitor turns windows of traffic into drift signals and a versioned decision policy. The
orchestrator debounces and submits retraining without waiting and runs the shadow gate and canary
guardrails. Prefect runs the long training job outside the scoring path. MLflow records every model
version with its tags and holds the aliases. Prometheus and Grafana make the system observable and
drive the canary guardrails. See `docs/architecture.md`.

## Quickstart

```bash
make setup && make up && make demo
```

`make up` downloads the improved CICIDS2017 release when it is missing, fits the Great Expectations
bounds once, and starts the Compose stack. `make demo` bootstraps the initial champion, injects a
covariate shift into a real stream, and narrates detection, retraining, shadow evaluation, the gate
decision, and rollback. Copy `.env.example` to `.env` and set the three secrets first. The Compose
stack is sized for about 10 GB of free RAM and the Kubernetes stack for about 12 GB (estimates;
neither has been measured).

## How it works

**Data layer.** Flows carry deterministic `uuid5` event ids, event time, and the allowlisted
features, and no label. Labels arrive on a separate topic after a delay of 2,000 to 10,000 events,
which is how intrusion labels arrive in practice. Identifier columns (flow id, IPs, source port,
timestamp) never reach the model, and for Kyoto the IDS, malware, and shellcode detector columns
are excluded because the labels derive from them. Both rules are unit-tested.

**Scoring consumer.** Avro decode, schema-level validation, Redis idempotency claims, Feast writes,
batched scoring (up to 256 events per call, 2 s timeout, 3 jittered retries), and the prediction log.
Failures go to `flows.dlq` with `error_type`, `error_msg`, `source_topic`, and `source_offset`. A
claim is a short lease that becomes a 48 h done key only after the prediction is flushed, so a
consumer killed mid-batch loses nothing. If it dies between the flush and the done key, that batch is
scored a second time.

**Stream features.** For CICIDS2017 the consumer computes per-source and per-destination
connection counts over 10 s and 60 s event-time windows, unique destination ports and hosts
(HyperLogLog), mean forward bytes, and SYN-flow share, using salted hashes of IPs as keys. Rows are
pushed online through a Feast `PushSource` and appended offline, so training reads exactly the
served values.

**Drift detection.** PSI with reference-quantile bins, an Evidently drift share, score PSI, KSWIN
on scores, and ADWIN on the delayed-label error. A versioned policy (`configs/drift_policy.yaml`)
flags a window when any signal crosses its threshold and emits a drift event after two consecutive
flagged windows, 2,000 labels since the last promotion, and a three-window cooldown. A failing
Great Expectations window never triggers retraining; it pauses it.

**Retraining.** The orchestrator submits the Prefect deployment with `timeout=0` and a concurrency
limit of one. The flow builds the newest labeled window with point-in-time features, validates it
against physical data-quality bounds, trains LightGBM with `scale_pos_weight` from the window, exports ONNX with a
parity check, compares champion and challenger on the same newest holdout, and registers the
challenger with tags.

**Promotion.** In shadow mode the consumer sends the same batches to the challenger, and both scores
land in one prediction record. After 3,000 labeled shadow events a paired bootstrap of the PR-AUC
difference decides: promote to canary only if the difference reaches 0.01 and the 95% interval lies
above zero. The canary serves 10% of traffic by a deterministic hash of the event id and is checked
against p99 latency, error rate, and positive-rate guardrails every 30 s. A breach rolls back
automatically; `make rollback DATASET=cicids2017` rolls back on demand.

## Evaluation

All runs write one JSON file to `results/` with the git SHA, config hash, environment, and hardware.
Throughput claims state their hardware and partition count. `make results` inserts a table below
an experiment when its results file exists.

### E1 Model quality (CICIDS2017)

Time-ordered results lead: the model trains on Monday to Wednesday and is tested on Thursday and
Friday, whose attack families never appear in training. A within-day split is a secondary view and
a random stratified split is an upper-bound reference only. Ablations drop `dst_port`, vary the
`attempted_policy` (default `benign`: rows labeled "Attempted" count as benign), and compare
CICFlowMeter features with and without the behavioral features. Reproduce with `make eval-e1`.

<!-- results:e1_model_quality:start -->
<!-- results:e1_model_quality:end -->

### E2 Drift detection benchmark

Shifts are injected into stationary base segments at a known onset; every detector and the
combined policy are scored on detection delay, false alarms, and misses. ADWIN depends on delayed
labels, so results are reported at label coverage 1.0 and 0.3. Reproduce with `make benchmark-drift`.

<!-- results:e2_drift_detection:start -->
<!-- results:e2_drift_detection:end -->

### E3 System load

Fixed-rate steps from 100 to 2,000 events per second, five minutes each, with the orchestrator
idle and with a retraining run forced mid-step, and with stream features on and off. Reproduce with
`make up && make bootstrap && make loadtest`.

<!-- results:e3_load:start -->
<!-- results:e3_load:end -->

### E3b Kubernetes autoscaling

The kind stack (Strimzi, KEDA, kube-prometheus-stack, MLflow, Prefect, and the application pods)
is sized for about 12 GB of free RAM (an estimate from the pod requests, not a measurement).
`make k8s-up` refuses to start while the Compose stack or another kind cluster is running. On a local kind cluster the load holds at 250 events/s, steps to 2,000
events/s, and drops back; KEDA scales the consumers on lag. Reproduce with `make k8s-up &&
make loadtest-k8s`.

<!-- results:e3b_k8s_autoscaling:start -->
<!-- results:e3b_k8s_autoscaling:end -->

### ONNX Runtime latency

Scoring latency of ONNX Runtime against native LightGBM inference at several batch sizes, with equal
thread counts for both. Reproduce with `make benchmark-onnx`.

<!-- results:onnx_latency:start -->
<!-- results:onnx_latency:end -->

### E4 End-to-end adaptation

Kyoto streams 2008 to 2015 twice from the same initial champion: once with retraining paused
(static) and once with the full policy (adaptive). CICIDS2017 streams the full week with the
policy enabled. Reproduce with `make eval-e4` (drives the live stack; several hours).

<!-- results:e4_adaptation:start -->
<!-- results:e4_adaptation:end -->

### E5 Promotion gate correctness

Three synthetic challengers go through the shadow gate against one champion on the same 3,000
labeled events: clearly better (trained on post-drift data), equal (same data and seed), and worse
(shuffled labels). Every alias change in a live run is appended to `results/promotions.jsonl`.
Reproduce with `make eval-e5`.

<!-- results:e5_gate:start -->
<!-- results:e5_gate:end -->

### E6 Recovery policy (Kyoto 2006+)

An offline replay of 2008 to 2015 compares eight ways to maintain the model: never retrain, retrain
every month and always deploy, retrain every month or every quarter behind a ranking gate, retrain
as soon as labelled errors pass a limit, the live drift policy, and a recovery policy with and
without a segment hold. The policy explains a loss of quality by traffic type and then waits, resets
the threshold, retrains, rolls back, or asks a person. The hold sends only the suspicious part of
the traffic to review, at most 5% of a day, and works without labels.
`docs/evaluation-protocol.md` fixes the settings, metrics, and success criteria. Settings are chosen
on 2008 to 2010. The report years 2011 to 2015 had been looked at during the design, so they are not
an untouched test. Reproduce with `make download-kyoto && make eval-e6-tune && make eval-e7`, then
commit the results and run `make eval-e6`.

<!-- results:e6_recovery:start -->
<!-- results:e6_recovery:end -->

### E7 Injected breaks (Kyoto 2006+)

Real days from 2008 to 2010 in random order, with one break at a random moment: a segment falls
silent, a new kind of normal traffic appears, or part of a segment starts to look like the other
class. The test asks whether the recovery policy names the right segment, how long that takes, how
often it names a cause when nothing happened, and what the segment hold saves. Reviewers are assumed
to be right and to answer by the next day. Reproduce with `make eval-e7`.

<!-- results:e7_injected_breaks:start -->
440 test scenarios. Policy: window_days 365, max_rows_per_class 120000, false_alarm_rate 0.03, recall_drop 0.05, confirm_days 3. Hold: factor 10, min_share 0.05, blame 0.5.

How fast the policy acts on the 264 harmful breaks, how often it does not act within 30 days when attacks start to look like normal traffic (96 breaks), and how often it resets the threshold or retrains on quiet days:

|  | Mean days to a useful action (30 if none) | No useful action | Hidden attacks: no action | Hidden attacks: no useful action | Resets and retrainings per 100 quiet days |
|---|---|---|---|---|---|
| Earlier choice: window_days 180, max_rows_per_class 60000, false_alarm_rate 0.02, recall_drop 0.2, confirm_days 7 | 22.4 | 40% [34%, 46%] | 44% [34%, 54%] | 59% [49%, 69%] | 0.23 |
| Policy | 19.1 | 26% [21%, 31%] | 3% [1%, 9%] | 21% [14%, 30%] | 0.61 |
| Policy with segment hold | 10.7 | 15% [11%, 20%] | 2% [1%, 7%] | 9% [5%, 17%] | 0.61 |

Share of breaks whose cause was named rightly within 30 days (95% interval), and the median delay:

| Break | Scenarios | Without labels | Hold started by labels | Policy, when it acts | Whichever came first | First cause wrong / none named (of these harmful) |
|---|---|---|---|---|---|---|
| All breaks | 360 | 51% [46%, 56%], 1.0 days | 34% [29%, 39%], 8.4 days | 65% [60%, 70%], 9.1 days | 86% [82%, 89%], 1.4 days | 21 / 29 (10) |
| Segment removed | 60 | 67% [54%, 77%], 1.3 days | 0% [0%, 6%] | 0% [0%, 6%] | 67% [54%, 77%], 1.3 days | 7 / 13 (9) |
| Segment added | 100 | 98% [93%, 99%], 0.8 days | 15% [9%, 23%], 9.7 days | 70% [60%, 78%], 7.4 days | 100% [96%, 100%], 0.8 days | 0 / 0 (0) |
| Segment shifted | 200 | 22% [17%, 29%], 1.3 days | 54% [47%, 60%], 8.3 days | 82% [76%, 87%], 9.4 days | 85% [79%, 89%], 5.8 days | 14 / 16 (1) |

Per 100 days without a break (18,010 days in total), 0.56 causes are named without labels and 0.61 by the policy. 1.50 holds start, of which 1.11 find too few wrong decisions to be useful.

Per day, over 30 days:

| Break |  | False alarms | Missed attacks | Reviews | Median days to a useful action (share of breaks) |
|---|---|---|---|---|---|
| All breaks | before the break | 11.9 | 10.7 | 0.0 |  |
| All breaks | after, policy | 63.1 | 36.4 | 0.0 | 15.4 (in 58%) |
| All breaks | after, with hold | 54.8 | 32.4 | 16.5 | 5.1 (in 68%) |
| Segment removed | before the break | 15.6 | 6.9 | 0.0 |  |
| Segment removed | after, policy | 8.9 | 5.0 | 0.0 | 26.2 (in 2%) |
| Segment removed | after, with hold | 8.8 | 4.9 | 0.7 | 21.3 (in 7%) |
| Segment added | before the break | 10.0 | 9.6 | 0.0 |  |
| Segment added | after, policy | 105.2 | 8.3 | 0.0 | 13.0 (in 82%) |
| Segment added | after, with hold | 85.4 | 7.5 | 22.0 | 1.0 (in 82%) |
| Segment shifted | before the break | 11.8 | 12.4 | 0.0 |  |
| Segment shifted | after, policy | 58.3 | 59.8 | 0.0 | 16.4 (in 62%) |
| Segment shifted | after, with hold | 53.3 | 53.1 | 18.5 | 7.7 (in 78%) |

What the reviews are worth when 5 of them cost as much as one wrong decision:

|  | Events reviewed | Reviews that avoided a wrong decision | Wrong decisions avoided | Net wrong decisions avoided per 1,000 events |
|---|---|---|---|---|
| Hold, at most 2% reviewed, test scenarios | 0.31% | 64% | 4.8% | +1.38 [+1.20, +1.56] |
| Hold, at most 5% reviewed, test scenarios | 0.64% | 69% | 10.6% | +3.13 [+2.71, +3.57] |
| Hold, at most 10% reviewed, test scenarios | 1.06% | 70% | 18.0% | +5.34 [+4.61, +6.07] |
| Same reviews nearest the threshold, test scenarios | 0.64% | 40% | 6.1% | +1.26 [+1.10, +1.43] |
| Hold, at most 2% reviewed, 2008 to 2010 | 0.26% | 47% | 3.8% | +0.69 [+0.34, +1.11] |
| Hold, at most 5% reviewed, 2008 to 2010 | 0.43% | 54% | 7.2% | +1.45 [+0.58, +2.53] |
| Hold, at most 10% reviewed, 2008 to 2010 | 0.60% | 59% | 11.2% | +2.36 [+0.76, +4.49] |
| Same reviews nearest the threshold, 2008 to 2010 | 0.43% | 44% | 5.9% | +1.04 [+0.99, +1.09] |

Does the hold still help when a wrong decision is worth more or fewer reviews, or when reviewers are worse? Net wrong decisions avoided per 1,000 events, test scenarios / 2008 to 2010; yes only if both intervals lie above zero:

|  | Worth 2 reviews | Worth 5 reviews | Worth 10 reviews | Worth 20 reviews |
|---|---|---|---|---|
| Reviewers right, next day | no (+1.2 / +0.2) | yes (+3.1 / +1.5) | yes (+3.8 / +1.9) | yes (+4.1 / +2.1) |
| Reviewers 10% wrong, next day | no (+0.4 / -0.6) | yes (+2.5 / +0.9) | yes (+3.2 / +1.5) | yes (+3.5 / +1.7) |
| Reviewers right, after 3 days | no (+0.9 / -0.4) | yes (+2.9 / +1.3) | yes (+3.6 / +1.8) | yes (+3.9 / +2.1) |
| Reviewers 10% wrong, after 3 days | no (+0.2 / -1.1) | yes (+2.3 / +0.7) | yes (+3.0 / +1.2) | yes (+3.3 / +1.5) |

_Source: `results/e7_injected_breaks.json`, run `2026-12-25T05-02-52Z_e7_injected_breaks`, git `550bfec`, hardware: Apple M4, 10 logical CPUs, 16 GB._
<!-- results:e7_injected_breaks:end -->

## Design decisions

`DECISIONS.md` records each significant choice with its alternatives. The main ones:
asynchronous retraining through a Prefect deployment (D-007), leased idempotency claims (D-003),
alias-based serving and rollback (D-005), a paired-bootstrap promotion gate, Redis for window state
instead of a JVM stream processor (D-014), a partitioned-parquet offline store behind the
Feast `PushSource` (D-006), and a recovery policy that acts on labelled error rates per traffic
type (D-028 to D-035).

## Limitations

- The first version reported 98% precision at 99% recall. No run or split reproduces that figure, so
  it is not used. E1 reports precision at recall 0.99 for every protocol.
- The initial champion is the only model that serves without passing the gate, because there is no
  incumbent to compare it against.
- The tree count (100) comes from a validation-only rule, but the analysis behind it used per-family
  recall on the test days, so E1's test numbers are not fully independent (DECISIONS D-019).
- Shadow pairs are held in the rollout controller's memory; a restart during shadow evaluation
  restarts the collection.
- Idempotency keys expire after 48 h, so a replay older than that can be scored again.
- Window state in Redis expires on wall-clock TTLs, so a replay much slower than real time can
  expire window members early.
- Kyoto features are discretized by AnoShift, so PSI bins collapse onto those levels; the 2006
  subset is dominated by attacks.
- E2 runs offline on shuffled base segments and uses event-count windows for both datasets; live
  Kyoto monitoring uses calendar months.
- The recovery policy, the segment hold, the decision log, and the ranking gate run in the E6 and E7
  replays only. The live stack still uses the drift policy and the PR-AUC gate.
- Without labels, the segment hold sees only traffic that is new or grows fast. It cannot see a
  change inside a large segment, for example attacks that start to look like the normal traffic of
  that segment. Such a change is found only when labels arrive.
- The segment hold is tuned and judged with reviewers who are always right and answer by the next
  day. E7 also reports it for reviewers who are wrong 10% of the time or need 3 days.
- Kafka runs a single broker with replication factor 1, and the kind cluster is a single node.
- Evidently costs about 0.6 s per window at the default sample size, which bounds how fast the
  monitor can close windows on large streams.
- The training flow validates with physical data-quality bounds (finite, non-null, within physical
  limits). Fitted percentile bounds would reject drifted windows as data-quality failures, so they
  are only a reported monitoring signal and never gate retraining (DECISIONS D-022).
- KSWIN tests one score in 100 because per-event tests fire in nearly every stationary window; it
  needs about 50,000 events before its first test (D-020).
- ADWIN and KSWIN detections stay flagged for the debounce span (policy version 5), so a single
  detection can emit a drift event and their false alarms enter the combined policy directly
  (D-023).
- Stream features cost about 18 Redis commands per event so that they do not depend on how Kafka
  splits polls (D-011); E3 reports the resulting throughput.
