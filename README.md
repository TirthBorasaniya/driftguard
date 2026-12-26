# DriftGuard: Real-Time Drift Detection Pipeline

DriftGuard is a streaming network intrusion detection service. It scores network flows from Kafka
in real time, stores one decision per event, and compares it with the label that arrives later. As
soon as the labelled errors pass a limit it says which traffic type is behind them and trains a new
model, which serves only after it beats the current one on the same live events in shadow mode, at
the threshold it would use. Meanwhile the suspicious part of the traffic goes to a review queue and
the rest is scored as usual. On CICIDS2017 the events that the model passes only narrowly wait there
as well, because an attack that no label has shown yet may be among them. Every model change is
reversible with one command. It runs on two datasets that exercise two kinds of drift: CICIDS2017
(DistriNet improved release), where new attack families appear on later days (abrupt drift), and
Kyoto 2006+ (AnoShift subsets), which shifts naturally over ten years (gradual drift).

<!-- results:headline:start -->
## Headline results

| Guarantee | Measured result | Evidence |
|---|---|---|
| Default retraining strategy with segment hold on unused injected breaks | 360 injected breaks with unused seeds: 63.0 [55.2, 71.4] wrong decisions per 1,000 events in the 30 days after a break; compared with no hold -7.4 [-8.3, -6.6], fewer; compared with the recovery policy -1.7 [-3.3, +0.0], no clear difference; 10.3 days to a useful action on harmful breaks (30 if none) | `results/e8_default_strategy.json` |
| Unknown attacks found with a detector that learned normal traffic only | 8 attacks on days that had been seen before: 61% of their events found on average, classifier alone 51%; compared with the same reviews nearest the threshold +2.2 [-1.5, +6.4] points at the same time and +4.6 [+1.0, +8.3] spread evenly; not every criterion met | `results/e9_unknown_attacks.json` |
| Work of reviewers with one answer per group of near-identical events | tuning days, not a test: 386 answers a day instead of 7,136, 0.10% of the events decided wrongly; share of an unknown attack found 59% instead of 55% | `results/e10_review_groups.json` |
| Recovery policy versus monthly retraining | Kyoto 2011 to 2015: ROC-AUC -0.0017 [-0.0030, +0.0025], tie; recall at 1% false alarms -0.0044 [-0.0123, +0.0025], tie; 28 model changes instead of 60 | `results/e6_recovery.json` |
| Recovery policy versus error-triggered retraining | Kyoto 2011 to 2015: ROC-AUC -0.0024 [-0.0058, -0.0002], worse, within margin; recall at 1% false alarms -0.0068 [-0.0160, -0.0017], worse, within margin; 28 model changes instead of 63 | `results/e6_recovery.json` |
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
  C -->|predictions.v1, events for review marked| K
  C -->|malformed| DLQ[(flows.dlq)]
  C -->|POST /score| S[Serving router: champion, challenger shadow, canary]
  K -->|predictions, labels| W[Decision writer]
  W --> D[(Postgres: decisions, labels, reviews)]
  D --> O[Orchestrator: retraining strategy, segment hold]
  O -->|held parts| C
  D <-->|questions, answers| V[Review API]
  O -->|run_deployment timeout=0| P[Prefect server + worker]
  P --> T[Training flow: window build, GX validation, train, evaluate]
  T --> ML[(MLflow registry: aliases)]
  O -->|champion, challenger| ML
  ML --> S
  K --> M[Monitor]
  M -->|drift.events| K
  S --> PR[Prometheus] --> G[Grafana]
  C --> PR
  M --> PR
  O --> PR
```

| Service | Role | Port |
|---|---|---|
| `kafka` | Event log (KRaft) | 9092 |
| `schema-registry` | Avro subjects, compatibility BACKWARD | 8081 |
| `redis` | Feast online store, idempotency keys, window state, rollout flags, held parts, running groups | 6379 |
| `postgres` | Decision log, review queue, state of the retraining strategy | not published |
| `producer` | Replay with event-time order, delayed labels, duplicate injection | n/a |
| `consumer` | Validation, dedup, stream features, scoring call, routing to review; fills the decision log | 9101 |
| `serving` | ONNX Runtime router: champion, challenger shadow, canary split | 8001 |
| `monitor` | Windowed drift signals and their policy | 9102 |
| `orchestrator` | Retraining strategy and segment hold | 9103 |
| `reviews` | Review API: questions for people, their answers, final decisions, state of the system | 8002 |
| `prefect-server`, `prefect-worker` | Retraining runs | 4200 |
| `mlflow` | Tracking and the model registry with aliases | 5000 |
| `prometheus`, `grafana` | Metrics, alerts, dashboards as code | 9090, 3000 |

**Why each service exists.** Kafka is the durable log that decouples producers, scoring, and
monitoring, and lets a crashed consumer resume without loss. The Schema Registry makes the Avro
contracts explicit and enforces backward compatibility. Redis holds everything that needs
low-latency shared state: the Feast online store, idempotency keys that turn at-least-once delivery
into effectively-once scoring, the sliding-window state of the stream features, and the rollout and
pause flags. Postgres holds what must be exact and must survive a crash: one decision per event, its
label, the reviews, and the state of the strategy. The consumer scores but never trains and never
waits for Postgres, so ingestion stays fast. The serving router owns model loading by MLflow alias,
so promotion and rollback are alias moves, not deployments. The orchestrator judges the model on
labelled decisions once per day of event time, asks for training runs, and decides which model
serves. The monitor turns windows of traffic into drift signals, which work without labels. Prefect
runs the long training job outside the scoring path. MLflow records every model version with its tags
and holds the aliases. Prometheus and Grafana make the system observable. See
`docs/architecture.md`.

## Quickstart

```bash
make setup && make up && make demo
```

`make setup` writes `.env` with generated secrets. `make up` downloads the improved CICIDS2017 release
when it is missing, fits the Great Expectations bounds once, and starts the Compose stack. `make demo`
trains a first model on synthetic traffic, plays twelve days in which new normal traffic appears, and
narrates the hold, the reviews, the retraining, the trial, and the recovery (`docs/demo.md`). The
Compose stack is sized for about 10 GB of free RAM and the Kubernetes stack for about 12 GB
(estimates; neither has been measured).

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

**Decision log.** A thread of the consumer service copies predictions and labels from Kafka into
Postgres. A unique key on the event id keeps the first decision of an event that was scored twice.
Scoring goes on while the database is down; the predictions wait in Kafka. The strategy, the trials,
and the review queue read the log, never the topic (D-031, D-039).

**Stream features.** For CICIDS2017 the consumer computes per-source and per-destination
connection counts over 10 s and 60 s event-time windows, unique destination ports and hosts
(HyperLogLog), mean forward bytes, and SYN-flow share, using salted hashes of IPs as keys. Rows are
pushed online through a Feast `PushSource` and appended offline, so training reads exactly the
served values.

**Retraining strategy.** Once per finished day of event time the orchestrator reads the labelled
decisions of the serving model. When the false-alarm rate or the miss rate of a window with at least
200 labelled events per class is clearly past its limit, it retrains and stores which traffic type
(protocol and service, for example) accounts for the change. The Prefect flow takes the newest
labelled events of the last 365 days, validates them against physical data-quality bounds, trains
LightGBM on four of five hours, sets the threshold on the others at a false-alarm budget of 1%, and
registers the ONNX model. A source can replace these settings: CICIDS2017 has a budget of 0.1% and
holds out blocks of ten minutes (D-043). An operator pause or a failing Great Expectations window stops
retraining.

**Trial and promotion.** The candidate answers the same events in shadow, and both scores are in the
log. It serves if it gains on ROC-AUC, on recall at the budget, or on the wrong decisions at the
thresholds in use, and loses on none of them, by paired bootstrap intervals. The replaced model stays
in shadow for 14 days and returns if it wins. The strategy saves its state with every step, so a
restart continues a trial and never repeats a promotion. `make rollback DATASET=cicids2017` rolls
back on demand, and the strategy goes on from there.

**Segment hold and reviews.** Beside the strategy, the hold watches parts of the traffic: a traffic
type within a score band. A part that suddenly surges is reviewed on trial, also without labels; a part
in which labels show most of the wrong decisions is held at once. Held events are marked in their
prediction and wait in the review queue, at most 5% of a day, while the rest is scored as usual. Good
verdicts or a new model end the hold.

**Questions and answers.** `make reviews` lists the open questions and
`make review GROUP=<id> VERDICT=normal` answers one. On CICIDS2017 near-identical events share a
question: they have the same reason, model, and traffic type, and their sizes lie in the same range. The
answer also counts for later events of the group, but the group asks again each time it has grown
tenfold, so nobody decides more than ten times what they could see (D-048). A day there begins with
room for 50 questions and gains one per 1,000 events, instead of 5% of the events (D-049). Every answer
is kept, also one that is changed later, and `GET /decisions?after=` lets another system follow the
final decisions (D-050).

**Unknown attacks.** The classifier can only know the attacks in its labels. On CICIDS2017 an event that
it passes only narrowly therefore goes to the review queue too. In the held-out blocks at most 0.1% of
the normal events raise an alarm and at most 1% reach the limit for a review; what lies between waits
for a person, within the same limit as the held parts (D-047). How well this works on data that nobody
has seen is not known yet.

A detector for unknown attacks is built and tested as well, but switched off, because E9 did not show
that it finds more than the same number of reviews nearest the threshold (D-046). It is trained on the
normal events of the same hours as the classifier. One part is a second LightGBM model that tells
normal events from mixed ones, whose columns come from different events; it notices values that are
ordinary one by one but do not belong together. The other part notices values that normal traffic
hardly ever reaches (D-044).

**Drift signals.** PSI with reference-quantile bins, an Evidently drift share, score PSI, KSWIN
on scores, and ADWIN on the delayed-label error. A versioned policy (`configs/drift_policy.yaml`)
flags a window when any signal crosses its threshold and emits a drift event after two consecutive
flagged windows, 2,000 labels since the last promotion, and a three-window cooldown. The events are
recorded and shown.

### Choosing a strategy

`strategy` in `configs/retrain.yaml`, or `RETRAIN_STRATEGY`, selects one of three:

- `error_triggered` (default) retrains as soon as labelled errors pass a limit.
- `recovery` waits until an excursion is confirmed, first tries a new threshold, and asks a person when
  evidence is missing. It is meant for sources where a training run or a label is expensive.
- `drift_signals` retrains on drift events and needs no decision log. A challenger must gain 0.01
  PR-AUC on 3,000 labelled shadow events and pass a canary stage: 10% of the traffic by a hash of the
  event id, checked against p99 latency, error rate, and positive-rate guardrails. Kubernetes runs this
  one, because its chart has no Postgres.

What the recovery policy saved and cost in the final run of E6, before the changes of D-036 and D-037:

<!-- results:e6_tradeoff:start -->
| 2011 to 2015 | Error-triggered (default) | Recovery policy |
|---|---|---|
| Model changes | 63 | 28 |
| Trainings | 101 | 38 |
| Labels used | 6,918,217 | 4,683,140 |
| Attacks caught at the served threshold | 93.4% | 92.3% |
| Normal events that raised an alarm | 4.3% | 3.4% |
| ROC-AUC, difference |  | -0.0024 [-0.0058, -0.0002], worse, within margin |
| Recall at 1% false alarms, difference |  | -0.0068 [-0.0160, -0.0017], worse, within margin |
| Wrong decisions in the 30 days from 2013-06-01 | 3,057 | 7,656 |
| Wrong decisions in the 30 days from 2014-08-05 | 12,609 | 24,550 |

_Source: `results/e6_recovery.json`, run `2026-12-25T06-26-12Z_e6_recovery`, git `2a2bfae`, hardware: Apple M4, 10 logical CPUs, 16 GB._
<!-- results:e6_tradeoff:end -->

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
as soon as labelled errors pass a limit, retrain on drift signals, and a recovery policy with and
without a segment hold. The policy explains a loss of quality by traffic type and then waits, resets
the threshold, retrains, rolls back, or asks a person. The hold sends only the suspicious part of
the traffic to review, at most 5% of a day. It can start without labels, which added almost nothing on
this traffic: labels started most of the holds and nearly all reviews.
`docs/evaluation-protocol.md` fixes the settings, metrics, and success criteria. Settings are chosen
on 2008 to 2010. The report years 2011 to 2015 had been looked at during the design, so they are not
an untouched test. The results come from the commits named below the tables; the recipe and the trial
have changed since (D-036, D-037), and E8 tests the present versions.

The policy meets both success criteria against monthly retraining. It loses to error-triggered
retraining: it ranks slightly worse, within the margins, and catches fewer attacks, but needs fewer
model changes, trainings, and labels. In the 30 days after both breaks it makes more wrong decisions
than any other arm that retrains on a schedule or on labelled errors. After the break of August 2014
it promotes a model whose threshold misses most attacks until the next retraining, because the model
had not learned from the busiest day of the new traffic and the trial compared rankings only. The hold
avoids more wrong decisions than the same number of reviews nearest the threshold. Error-triggered
retraining with the segment hold became the default after this run (D-038).

The break date found for August 2014 lies before the change of traffic that makes the models fail, so
the recovery time of 0 days in its table does not describe the recovery.

<!-- results:e6_recovery:start -->
2011 to 2015, mean over months and 5 seeds. Settings chosen on 2008 to 2010: window_days 365, max_rows_per_class 120000, false_alarm_rate 0.03, recall_drop 0.05, confirm_days 3. Monthly targets: ROC-AUC 0.949, recall 0.837.

| Arm | ROC-AUC | Recall at 1% false alarms | False alarms served: share of normal events (count) | Recall served | Months below target (ROC-AUC / recall) | Model changes / trainings | Threshold resets | Labels used / reviews |
|---|---|---|---|---|---|---|---|---|
| Never retrain | 0.718 | 0.196 | 40.1% (599,513) | 0.754 | 38.0 / 60.0 | 0.0 / 0.0 | 0.0 | 0 / 0 |
| Monthly, always deploy | 0.983 | 0.887 | 4.5% (41,355) | 0.931 | 3.0 / 17.0 | 60.0 / 60.0 | 0.0 | 6,290,738 / 0 |
| Monthly, ranking gate | 0.982 | 0.881 | 5.0% (45,897) | 0.934 | 4.0 / 18.0 | 37.4 / 60.0 | 0.0 | 6,355,230 / 0 |
| Quarterly, ranking gate | 0.971 | 0.851 | 6.4% (87,020) | 0.922 | 8.4 / 20.4 | 14.2 / 20.0 | 0.0 | 3,368,302 / 0 |
| Error-triggered, ranking gate | 0.984 | 0.889 | 4.3% (39,367) | 0.934 | 3.0 / 16.0 | 63.0 / 100.8 | 0.0 | 6,918,217 / 0 |
| Drift signals, PR-AUC gate | 0.942 | 0.716 | 11.0% (161,601) | 0.862 | 18.0 / 35.0 | 3.2 / 15.0 | 0.0 | 7,807,451 / 0 |
| Recovery policy | 0.981 | 0.883 | 3.4% (39,455) | 0.923 | 3.4 / 19.0 | 27.8 / 38.0 | 6.2 | 4,683,140 / 0 |
| Recovery policy with segment hold | 0.981 | 0.883 | 3.4% (38,982) | 0.936 | 3.4 / 19.0 | 27.8 / 38.0 | 6.2 | 4,683,140 / 139,792 |

Difference from *Monthly, always deploy*, 95% interval over blocks of days and seeds:

| Arm | ROC-AUC | Recall at 1% false alarms | False alarms served | Recall served |
|---|---|---|---|---|
| Never retrain | -0.2647 [-0.2727, -0.2568], worse | -0.6914 [-0.7073, -0.6749], worse | +0.3561 [+0.3489, +0.3687], higher | -0.1768 [-0.1873, -0.1648], lower |
| Monthly, ranking gate | -0.0008 [-0.0018, -0.0002], worse, within margin | -0.0062 [-0.0118, +0.0025], tie | +0.0057 [+0.0022, +0.0092], higher | +0.0025 [-0.0001, +0.0048], no clear difference |
| Quarterly, ranking gate | -0.0121 [-0.0139, -0.0106], worse | -0.0359 [-0.0422, -0.0286], worse | +0.0196 [+0.0169, +0.0224], higher | -0.0094 [-0.0123, -0.0069], lower |
| Error-triggered, ranking gate | +0.0007 [-0.0006, +0.0051], tie | +0.0024 [-0.0032, +0.0116], tie | -0.0014 [-0.0087, +0.0048], no clear difference | +0.0024 [-0.0010, +0.0057], no clear difference |
| Drift signals, PR-AUC gate | -0.0414 [-0.0454, -0.0381], worse | -0.1714 [-0.1838, -0.1603], worse | +0.0659 [+0.0606, +0.0716], higher | -0.0697 [-0.0766, -0.0646], lower |
| Recovery policy | -0.0017 [-0.0030, +0.0025], tie | -0.0044 [-0.0123, +0.0025], tie | -0.0102 [-0.0168, -0.0063], lower | -0.0082 [-0.0138, -0.0026], lower |

Difference from *Error-triggered, ranking gate*, 95% interval over blocks of days and seeds:

| Arm | ROC-AUC | Recall at 1% false alarms | False alarms served | Recall served |
|---|---|---|---|---|
| Recovery policy | -0.0024 [-0.0058, -0.0002], worse, within margin | -0.0068 [-0.0160, -0.0017], worse, within margin | -0.0089 [-0.0133, -0.0045], lower | -0.0106 [-0.0159, -0.0061], lower |

Difference from *Recovery policy*, 95% interval over blocks of days and seeds:

| Arm | ROC-AUC | Recall at 1% false alarms | False alarms served | Recall served |
|---|---|---|---|---|
| Recovery policy with segment hold | +0.0000 [+0.0000, +0.0000], tie | +0.0000 [+0.0000, +0.0000], tie | -0.0005 [-0.0008, -0.0000], lower | +0.0127 [+0.0117, +0.0139], higher |

Break of 2013-06-01, errors and reviews in the first 30 days (share of normal events, attacks, and all events):

| Arm | Days to the first useful action | Days until ROC-AUC is back at the target | False alarms | Missed attacks | Reviews |
|---|---|---|---|---|---|
| Never retrain | never | never | 699 (25.9%) | 85,730 (35.5%) | 0 (0.0%) |
| Monthly, always deploy | 0 | 0 | 448 (16.6%) | 743 (0.3%) | 0 (0.0%) |
| Monthly, ranking gate | 4 | 0 | 445 (16.5%) | 1,658 (0.7%) | 0 (0.0%) |
| Quarterly, ranking gate | 35 | 0 | 397 (14.7%) | 6,131 (2.5%) | 0 (0.0%) |
| Error-triggered, ranking gate | 5 | 0 | 428 (15.9%) | 2,629 (1.1%) | 0 (0.0%) |
| Drift signals, PR-AUC gate | never | 0 | 146 (5.4%) | 48,870 (20.2%) | 0 (0.0%) |
| Recovery policy | 8 | 0 | 207 (7.7%) | 7,449 (3.1%) | 0 (0.0%) |
| Recovery policy with segment hold | 0 | 0 | 207 (7.7%) | 6,028 (2.5%) | 1,437 (0.6%) |

Break of 2014-08-05, errors and reviews in the first 30 days (share of normal events, attacks, and all events):

| Arm | Days to the first useful action | Days until ROC-AUC is back at the target | False alarms | Missed attacks | Reviews |
|---|---|---|---|---|---|
| Never retrain | never | never | 16,898 (88.4%) | 20,223 (30.9%) | 0 (0.0%) |
| Monthly, always deploy | 27 | 0 | 13,074 (68.4%) | 4,123 (6.3%) | 0 (0.0%) |
| Monthly, ranking gate | 29 | 0 | 16,346 (85.5%) | 3,399 (5.2%) | 0 (0.0%) |
| Quarterly, ranking gate | 59 | 0 | 17,483 (91.5%) | 2,622 (4.0%) | 0 (0.0%) |
| Error-triggered, ranking gate | 23 | 0 | 8,988 (47.0%) | 3,620 (5.5%) | 0 (0.0%) |
| Drift signals, PR-AUC gate | 90 | 89 | 11,976 (62.7%) | 19,090 (29.2%) | 0 (0.0%) |
| Recovery policy | 33 | 0 | 10,582 (55.4%) | 13,967 (21.3%) | 0 (0.0%) |
| Recovery policy with segment hold | 20 | 0 | 10,129 (53.0%) | 12,940 (19.8%) | 2,103 (2.5%) |

What the reviews of the segment hold are worth when 5 of them cost as much as one wrong decision:

|  | Events reviewed | Reviews that avoided a wrong decision | Wrong decisions avoided | Net wrong decisions avoided per 1,000 events |
|---|---|---|---|---|
| Hold, at most 2% reviewed, 2011 to 2015 | 0.89% | 79% | 9.2% | +5.24 [+4.57, +5.90] |
| Hold, at most 5% reviewed, 2011 to 2015 | 1.79% | 80% | 18.5% | +10.65 [+9.13, +12.18] |
| Hold, at most 10% reviewed, 2011 to 2015 | 2.75% | 80% | 28.6% | +16.47 [+13.89, +19.12] |
| Same reviews nearest the threshold, 2011 to 2015 | 1.79% | 40% | 9.4% | +3.63 [+3.36, +3.89] |

With the first seed 43 holds ended. 7 of them started without labels. They sent 1.2% of the reviews and found 1.1% of the wrong decisions.

Does the hold still help when a wrong decision is worth more or fewer reviews, or when reviewers are worse? Net wrong decisions avoided per 1,000 events:

|  | Worth 2 reviews | Worth 5 reviews | Worth 10 reviews | Worth 20 reviews |
|---|---|---|---|---|
| Reviewers right, next day | yes (+5.3) | yes (+10.7) | yes (+12.4) | yes (+13.3) |
| Reviewers 10% wrong, next day | yes (+3.5) | yes (+8.9) | yes (+10.8) | yes (+11.7) |
| Reviewers right, after 3 days | yes (+5.3) | yes (+10.7) | yes (+12.5) | yes (+13.4) |
| Reviewers 10% wrong, after 3 days | yes (+3.4) | yes (+8.9) | yes (+10.8) | yes (+11.7) |

Per year. AUPRC depends on the attack share, so it is shown next to it:

| Year | Attack share | ROC-AUC, monthly | ROC-AUC, policy | Recall at 1% false alarms, monthly | Recall at 1% false alarms, policy | AUPRC, monthly | AUPRC, policy |
|---|---|---|---|---|---|---|---|
| 2011 | 68% | 0.999 | 0.998 | 0.963 | 0.948 | 0.998 | 0.998 |
| 2012 | 48% | 0.999 | 0.998 | 0.976 | 0.969 | 0.997 | 0.996 |
| 2013 | 80% | 0.997 | 0.996 | 0.946 | 0.936 | 0.999 | 0.999 |
| 2014 | 88% | 0.958 | 0.952 | 0.798 | 0.808 | 0.989 | 0.988 |
| 2015 | 87% | 0.963 | 0.963 | 0.752 | 0.753 | 0.994 | 0.994 |

<details><summary>Every setting of the grid</summary>

| Arm | Setting | ROC-AUC | Recall at 1% false alarms | Model changes |
|---|---|---|---|---|
| Monthly, always deploy | window_days 30, max_rows_per_class 20000 | 0.9783 | 0.8441 | 57.0 |
| Monthly, always deploy | window_days 30, max_rows_per_class 60000 | 0.9809 | 0.8626 | 60.0 |
| Monthly, always deploy | window_days 30, max_rows_per_class 120000 | 0.9820 | 0.8657 | 60.0 |
| Monthly, always deploy | window_days 60, max_rows_per_class 20000 | 0.9784 | 0.8510 | 57.0 |
| Monthly, always deploy | window_days 60, max_rows_per_class 60000 | 0.9817 | 0.8751 | 60.0 |
| Monthly, always deploy | window_days 60, max_rows_per_class 120000 | 0.9831 | 0.8821 | 60.0 |
| Monthly, always deploy | window_days 90, max_rows_per_class 20000 | 0.9791 | 0.8505 | 57.0 |
| Monthly, always deploy | window_days 90, max_rows_per_class 60000 | 0.9814 | 0.8749 | 60.0 |
| Monthly, always deploy | window_days 90, max_rows_per_class 120000 | 0.9818 | 0.8835 | 60.0 |
| Monthly, always deploy | window_days 180, max_rows_per_class 20000 | 0.9782 | 0.8528 | 58.0 |
| Monthly, always deploy | window_days 180, max_rows_per_class 60000 | 0.9821 | 0.8728 | 60.0 |
| Monthly, always deploy | window_days 180, max_rows_per_class 120000 | 0.9823 | 0.8766 | 60.0 |
| Monthly, always deploy | window_days 365, max_rows_per_class 20000 | 0.9774 | 0.8417 | 57.0 |
| Monthly, always deploy | window_days 365, max_rows_per_class 60000 | 0.9830 | 0.8816 | 60.0 |
| Monthly, always deploy | window_days 365, max_rows_per_class 120000 | 0.9828 | 0.8858 | 60.0 |
| Recovery policy | false_alarm_rate 0.02, recall_drop 0.03, confirm_days 3 | 0.9818 | 0.8846 | 39.0 |
| Recovery policy | false_alarm_rate 0.02, recall_drop 0.03, confirm_days 7 | 0.9807 | 0.8777 | 36.0 |
| Recovery policy | false_alarm_rate 0.02, recall_drop 0.05, confirm_days 3 | 0.9815 | 0.8812 | 36.0 |
| Recovery policy | false_alarm_rate 0.02, recall_drop 0.05, confirm_days 7 | 0.9803 | 0.8805 | 27.0 |
| Recovery policy | false_alarm_rate 0.02, recall_drop 0.1, confirm_days 3 | 0.9788 | 0.8670 | 27.0 |
| Recovery policy | false_alarm_rate 0.02, recall_drop 0.1, confirm_days 7 | 0.9790 | 0.8662 | 19.0 |
| Recovery policy | false_alarm_rate 0.03, recall_drop 0.03, confirm_days 3 | 0.9810 | 0.8759 | 39.0 |
| Recovery policy | false_alarm_rate 0.03, recall_drop 0.03, confirm_days 7 | 0.9799 | 0.8745 | 22.0 |
| Recovery policy | false_alarm_rate 0.03, recall_drop 0.05, confirm_days 3 | 0.9826 | 0.8840 | 31.0 |
| Recovery policy | false_alarm_rate 0.03, recall_drop 0.05, confirm_days 7 | 0.9789 | 0.8624 | 18.0 |
| Recovery policy | false_alarm_rate 0.03, recall_drop 0.1, confirm_days 3 | 0.9789 | 0.8677 | 18.0 |
| Recovery policy | false_alarm_rate 0.03, recall_drop 0.1, confirm_days 7 | 0.9791 | 0.8631 | 11.0 |
| Recovery policy | false_alarm_rate 0.05, recall_drop 0.03, confirm_days 3 | 0.9796 | 0.8712 | 29.0 |
| Recovery policy | false_alarm_rate 0.05, recall_drop 0.03, confirm_days 7 | 0.9784 | 0.8629 | 16.0 |
| Recovery policy | false_alarm_rate 0.05, recall_drop 0.05, confirm_days 3 | 0.9805 | 0.8775 | 25.0 |
| Recovery policy | false_alarm_rate 0.05, recall_drop 0.05, confirm_days 7 | 0.9781 | 0.8674 | 14.0 |
| Recovery policy | false_alarm_rate 0.05, recall_drop 0.1, confirm_days 3 | 0.9807 | 0.8675 | 18.0 |
| Recovery policy | false_alarm_rate 0.05, recall_drop 0.1, confirm_days 7 | 0.9779 | 0.8468 | 7.0 |
| Error-triggered, ranking gate | false_alarm_rate 0.02, recall_drop 0.03 | 0.9827 | 0.8917 | 76.0 |
| Error-triggered, ranking gate | false_alarm_rate 0.02, recall_drop 0.05 | 0.9826 | 0.8931 | 67.0 |
| Error-triggered, ranking gate | false_alarm_rate 0.02, recall_drop 0.1 | 0.9821 | 0.8936 | 66.0 |
| Error-triggered, ranking gate | false_alarm_rate 0.03, recall_drop 0.03 | 0.9830 | 0.8856 | 67.0 |
| Error-triggered, ranking gate | false_alarm_rate 0.03, recall_drop 0.05 | 0.9834 | 0.8866 | 61.0 |
| Error-triggered, ranking gate | false_alarm_rate 0.03, recall_drop 0.1 | 0.9841 | 0.8914 | 52.0 |
| Error-triggered, ranking gate | false_alarm_rate 0.05, recall_drop 0.03 | 0.9828 | 0.8864 | 72.0 |
| Error-triggered, ranking gate | false_alarm_rate 0.05, recall_drop 0.05 | 0.9824 | 0.8883 | 58.0 |
| Error-triggered, ranking gate | false_alarm_rate 0.05, recall_drop 0.1 | 0.9816 | 0.8906 | 49.0 |

</details>

_Source: `results/e6_recovery.json`, run `2026-12-25T06-26-12Z_e6_recovery`, git `2a2bfae`, hardware: Apple M4, 10 logical CPUs, 16 GB._
<!-- results:e6_recovery:end -->

### E7 Injected breaks (Kyoto 2006+)

Real days from 2008 to 2010 in random order, with one break at a random moment: a segment falls
silent, a new kind of normal traffic appears, or part of a segment starts to look like the other
class. The test asks whether the recovery policy names the right segment, how long that takes, how
often it names a cause when nothing happened, and what the segment hold saves. Reviewers are assumed
to be right and to answer by the next day. This run, too, describes the recovery policy before the
changes of D-036 and D-037.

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

### E8 Default strategy on unused breaks (Kyoto 2006+)

The scenarios of E7 with seeds that neither tuning nor E7 used. The default strategy, retraining on
labelled errors with the segment hold beside it, is compared with the recovery policy and with itself
before the training split and the trial were changed. Rules and arms are in
`docs/evaluation-protocol.md`. Reproduce with `make eval-e8`.

The default makes 63.0 wrong decisions per 1,000 events in the 30 days after a break, and 70.4
without the segment hold. The changes to the training split and the trial take off 2.5: the default
misses 20.5 attacks per 1,000 events instead of 23.5, with about as many false alarms. No gain had
been expected here, because no injected traffic fills a single day.

Against the recovery policy the result depends on the hold. Without it the default is clearly
better. With the hold beside both, the remaining difference of 1.7 is not clear, and the recovery
policy needs 41% fewer trainings, 36% fewer model changes, and 9% fewer labels. The default stays,
because it is not clearly worse on any kind of break and does better after the two real breaks (E6
and the replay below). `recovery` with the hold is the alternative where trainings or labels are
expensive.

Shifted segments remain the hard case: with the hold, 81 of 1,000 decisions are still wrong there.
Holds that start without labels find 35% of the wrong decisions that reviews catch on these breaks,
far more than on real traffic.

<!-- results:e8_default_strategy:start -->
440 scenarios with unused seeds. Wrong decisions (false alarms and missed attacks) per 1,000 events in the 30 days after the break, with a 95% interval over scenarios:

|  | All breaks (360) | Segment removed (60) | Segment added (100) | Segment shifted (200) |
|---|---|---|---|---|
| Default, with segment hold | 63.0 [55.2, 71.4] | 15.0 [11.5, 21.2] | 47.3 [40.7, 54.6] | 80.9 [67.5, 94.5] |
| Recovery policy, with segment hold | 64.7 [56.8, 73.4] | 16.7 [12.3, 24.4] | 50.9 [44.4, 58.1] | 81.3 [67.4, 95.2] |
| Default before the fix, with segment hold | 65.5 [57.6, 73.8] | 21.1 [12.4, 35.2] | 48.9 [42.2, 56.2] | 83.4 [70.4, 96.5] |
| Default, without hold | 70.4 [62.1, 79.4] | 15.1 [11.6, 21.2] | 57.4 [49.7, 65.9] | 87.7 [73.9, 101.7] |
| Recovery policy, without hold | 73.5 [64.8, 82.7] | 16.9 [12.3, 24.6] | 63.0 [55.3, 71.7] | 89.2 [74.7, 104.0] |
| Default before the fix, without hold | 73.6 [65.3, 82.5] | 21.2 [12.5, 35.3] | 59.8 [52.0, 68.6] | 90.8 [77.3, 104.6] |

Differences on the same scenarios, per 1,000 events:

|  | All breaks (360) | Segment removed (60) | Segment added (100) | Segment shifted (200) |
|---|---|---|---|---|
| Default minus recovery policy, both with segment hold | -1.7 [-3.3, +0.0], no clear difference | -1.6 [-3.8, -0.2], fewer | -3.6 [-7.2, +0.4], no clear difference | -0.4 [-2.3, +1.5], no clear difference |
| Default minus default before the fix, both with segment hold | -2.5 [-4.3, -0.7], fewer | -6.1 [-18.4, +0.1], no clear difference | -1.6 [-3.7, +0.4], no clear difference | -2.5 [-5.1, -0.1], fewer |
| Default minus recovery policy, both without hold | -3.0 [-4.9, -1.1], fewer | -1.8 [-4.1, -0.2], fewer | -5.7 [-9.8, -1.0], fewer | -1.5 [-3.6, +0.5], no clear difference |
| Default minus default before the fix, both without hold | -3.2 [-5.2, -1.2], fewer | -6.1 [-18.5, +0.1], no clear difference | -2.5 [-5.0, -0.1], fewer | -3.1 [-6.1, -0.2], fewer |
| Default with minus without segment hold | -7.4 [-8.3, -6.6], fewer | -0.1 [-0.3, -0.0], fewer | -10.1 [-11.6, -8.7], fewer | -6.8 [-8.0, -5.7], fewer |

Speed on the 270 harmful breaks and cost per scenario of 100,789 events:

|  | Mean days to a useful action (30 if none), with / without hold | No useful action, with / without hold | Resets and retrainings per 100 quiet days | Trainings / model changes | Labels used |
|---|---|---|---|---|---|
| Default | 10.3 / 17.7 | 16% / 31% | 1.00 | 2.28 / 1.18 | 107,805 |
| Recovery policy | 10.7 / 18.9 | 16% / 30% | 0.60 | 1.35 / 0.75 | 98,179 |
| Default before the fix | 10.5 / 18.1 | 15% / 30% | 1.05 | 2.13 / 1.15 | 108,214 |

The default names the changed segment first in 84% [80%, 87%] of the breaks: 45% [40%, 50%] without labels and 68% [63%, 73%] by a labelled hold or at a retraining.

What the reviews beside the default are worth when 5 of them cost as much as one wrong decision:

|  | Events reviewed | Reviews that avoided a wrong decision | Wrong decisions avoided | Net wrong decisions avoided per 1,000 events |
|---|---|---|---|---|
| Hold, at most 2% reviewed, test scenarios | 0.24% | 60% | 3.7% | +0.95 [+0.82, +1.07] |
| Hold, at most 5% reviewed, test scenarios | 0.48% | 65% | 8.0% | +2.14 [+1.86, +2.44] |
| Hold, at most 10% reviewed, test scenarios | 0.81% | 66% | 14.0% | +3.76 [+3.25, +4.28] |
| Same reviews nearest the threshold, test scenarios | 0.48% | 41% | 5.0% | +0.99 [+0.87, +1.10] |

Holds that started without labels sent 24.8% of the reviews and found 34.7% of the wrong decisions.

Does the hold still help when a wrong decision is worth more or fewer reviews, or when reviewers are worse? Net wrong decisions avoided per 1,000 events:

|  | Worth 2 reviews | Worth 5 reviews | Worth 10 reviews | Worth 20 reviews |
|---|---|---|---|---|
| Reviewers right, next day | yes (+0.7) | yes (+2.1) | yes (+2.6) | yes (+2.9) |
| Reviewers 10% wrong, next day | no (+0.1) | yes (+1.7) | yes (+2.2) | yes (+2.5) |
| Reviewers right, after 3 days | yes (+0.4) | yes (+1.9) | yes (+2.4) | yes (+2.7) |
| Reviewers 10% wrong, after 3 days | no (-0.1) | yes (+1.5) | yes (+2.0) | yes (+2.3) |

_Source: `results/e8_default_strategy.json`, run `2026-12-25T20-58-18Z_e8_default_strategy`, git `adf926f`, hardware: Apple M4, 10 logical CPUs, 16 GB._
<!-- results:e8_default_strategy:end -->

#### Diagnostic replay of 2011 to 2015

What the changes do on the years that suggested them. This is not a test: the years had been seen, and
the default was chosen on them. The untouched test will be Wikipedia edits. Reproduce with
`make eval-e8-diagnostic`.

The default ties with monthly retraining and with the recovery policy on ranking, and it catches
more attacks than both. In August 2014 the recovery policy no longer serves a threshold that misses
most attacks: in the 30 days from 23 August it misses 5.2% of them. In the 30 days after both breaks
it still makes more wrong decisions than the default, 5,233 instead of 2,403 and 19,627 instead of
14,339, both with the hold. The changes also make the default retrain more often: 116 trainings and
75 model changes in five years, instead of 101 and 63 in E6. The hold avoids 14% of its wrong
decisions, and holds that start without labels find 1.2% of these.

<!-- results:e8_diagnostic:start -->
**Diagnostic, not a test.** 2011 to 2015 had been seen, and August 2014 suggested the changes that are replayed here. Mean over months and 3 seeds:

| Arm | ROC-AUC | Recall at 1% false alarms | False alarms served: share of normal events (count) | Recall served | Model changes / trainings | Labels used / reviews |
|---|---|---|---|---|---|---|
| Monthly, always deploy | 0.983 | 0.888 | 4.9% (47,039) | 0.939 | 60.0 / 60.0 | 6,290,781 / 0 |
| Error-triggered, ranking gate | 0.983 | 0.894 | 4.3% (42,564) | 0.942 | 74.7 / 115.7 | 7,003,168 / 0 |
| Error-triggered with segment hold | 0.983 | 0.894 | 4.3% (42,266) | 0.950 | 74.7 / 115.7 | 7,003,168 / 81,858 |
| Recovery policy | 0.981 | 0.888 | 4.1% (51,315) | 0.935 | 38.3 / 46.3 | 4,769,995 / 0 |
| Recovery policy with segment hold | 0.981 | 0.888 | 4.1% (50,520) | 0.946 | 38.3 / 46.3 | 4,769,995 / 120,983 |

|  | ROC-AUC | Recall at 1% false alarms | False alarms served | Recall served |
|---|---|---|---|---|
| Error-triggered minus monthly, always deploy | +0.0004 [-0.0018, +0.0052], tie | +0.0060 [-0.0045, +0.0131], tie | -0.0061 [-0.0134, +0.0004], no clear difference | +0.0030 [+0.0006, +0.0054], higher |
| Error-triggered minus recovery policy | +0.0025 [-0.0005, +0.0070], tie | +0.0062 [-0.0006, +0.0135], tie | +0.0019 [-0.0069, +0.0094], no clear difference | +0.0075 [+0.0031, +0.0125], higher |

Break of 2013-06-01, errors and reviews in the first 30 days (share of normal events, attacks, and all events):

| Arm | Days to the first useful action | Days until ROC-AUC is back at the target | False alarms | Missed attacks | Reviews |
|---|---|---|---|---|---|
| Monthly, always deploy | 0 | 0 | 342 (12.7%) | 1,310 (0.5%) | 0 (0.0%) |
| Error-triggered, ranking gate | 5 | 0 | 382 (14.2%) | 2,378 (1.0%) | 0 (0.0%) |
| Error-triggered with segment hold | 5 | 0 | 382 (14.2%) | 2,021 (0.8%) | 359 (0.1%) |
| Recovery policy | 7 | 0 | 211 (7.8%) | 5,860 (2.4%) | 0 (0.0%) |
| Recovery policy with segment hold | 0 | 0 | 211 (7.8%) | 5,022 (2.1%) | 846 (0.3%) |

Break of 2014-08-23, errors and reviews in the first 30 days (share of normal events, attacks, and all events):

| Arm | Days to the first useful action | Days until ROC-AUC is back at the target | False alarms | Missed attacks | Reviews |
|---|---|---|---|---|---|
| Monthly, always deploy | 9 | 7 | 13,429 (33.0%) | 5,987 (7.6%) | 0 (0.0%) |
| Error-triggered, ranking gate | 5 | 5 | 10,097 (24.8%) | 4,852 (6.2%) | 0 (0.0%) |
| Error-triggered with segment hold | 2 | 5 | 9,808 (24.1%) | 4,531 (5.8%) | 1,197 (1.0%) |
| Recovery policy | 7 | 6 | 16,574 (40.7%) | 4,042 (5.2%) | 0 (0.0%) |
| Recovery policy with segment hold | 2 | 6 | 15,788 (38.8%) | 3,840 (4.9%) | 2,076 (1.7%) |

The segment hold beside error-triggered retraining:

|  | Events reviewed | Reviews that avoided a wrong decision | Wrong decisions avoided | Net wrong decisions avoided per 1,000 events |
|---|---|---|---|---|
| Hold, at most 2% reviewed, 2011 to 2015 | 0.52% | 75% | 6.9% | +2.88 [+2.30, +3.52] |
| Hold, at most 5% reviewed, 2011 to 2015 | 1.05% | 76% | 14.0% | +5.90 [+4.63, +7.27] |
| Hold, at most 10% reviewed, 2011 to 2015 | 1.63% | 77% | 21.9% | +9.22 [+7.14, +11.42] |
| Same reviews nearest the threshold, 2011 to 2015 | 1.05% | 42% | 7.6% | +2.26 [+2.12, +2.40] |

Holds that started without labels sent 1.4% of the reviews and found 1.2% of the wrong decisions.

_Source: `results/e8_diagnostic.json`, run `2026-12-25T21-12-41Z_e8_diagnostic`, git `adf926f`, hardware: Apple M4, 10 logical CPUs, 16 GB._
<!-- results:e8_diagnostic:end -->

### E9 Unknown attacks (CICIDS2017)

The classifier knows only the attacks of its training days. In this test a detector runs beside it that
has learned normal traffic only: it flags events with an unusual combination of values or with extreme
ones, and sends them to the review queue under the cap that the segment hold uses. The test asks how
many events of unknown attacks both find together, compared with the classifier alone and with the
same number of reviews on the events nearest its threshold. Thursday and Friday had been seen before,
so they are not an untouched test; the detector was developed on the other days. Rules and success
criteria are in `docs/unknown-attacks.md`. Reproduce with `make eval-e9`.

The detector does not pass. It finds 61% of the events of an unknown attack on average and the
classifier alone 51%, but the same number of reviews nearest the threshold, spent in the same minutes,
finds 59%, and that difference is not clear. The detector is ahead of reviews spread evenly over the
day, it stays ahead without the attack that helps it most, and its reviews are worth their cost. All
three conditions had to hold, so it is switched off (D-046).

Four of the eight attacks, the web attacks and the DDoS, set off the classifier although it has never
seen them. The detector flags most events of the two port scans, but the cap leaves room for only 12%
and 21% of them. It misses 90% of the botnet, whose traffic looks normal to both models, and about
half of the infiltration.

In use are reviews just below the threshold instead (D-047). The protocol had planned such reviews
before the run, as two comparisons for the detector. The one that needs no detector, spread evenly,
finds 57%, but whether its reviews are worth their cost is not clear: +3.66 [-3.72, +10.42] missed
attacks avoided per 1,000 events. The protocol set no criterion for it, and the live rule differs,
because the arm looks at ten minutes of traffic before it chooses. So E9 is a reason to try these
reviews, not a test of them. Their untouched test will be Wikipedia edits.

<!-- results:e9_unknown_attacks:start -->
**Thursday and Friday had been seen before the detector existed**; it was developed without them. 909,632 events with 8 attacks of families that the classifier has never seen, mean over 5 seeds. The classifier may flag 0.1% of normal events, the detector 0.1%, and at most 5% of a day goes to review. Share of the events of each attack that raise an alarm or go to review:

| Attack (events) | Classifier alone | Same reviews nearest the threshold, same time | Same reviews nearest the threshold, spread evenly | With detector |
|---|---|---|---|---|
| Web Attack - Brute Force (73) | 100% | 100% | 100% | 100% |
| Web Attack - XSS (18) | 100% | 100% | 100% | 100% |
| Web Attack - SQL Injection (13) | 100% | 100% | 100% | 100% |
| Infiltration - Portscan (71,767) | 0% | 14% | 6% | 21% |
| Infiltration (36) | 3% | 40% | 36% | 47% |
| Botnet (736) | 5% | 7% | 8% | 10% |
| Portscan (159,066) | 0% | 11% | 4% | 12% |
| DDoS (95,144) | 100% | 100% | 100% | 100% |
| **Mean over the attacks** | **51%** | **59%** | **57%** | **61%** |

Difference of the means in percentage points with a 95% interval over blocks of time and seeds, and what is left of it without one attack:

|  | Difference | Smallest without one attack |
|---|---|---|
| Detector minus classifier alone | +10.2 [+7.3, +13.6] | +5.3 (without Infiltration) |
| Detector minus same reviews nearest the threshold, same time | +2.2 [-1.5, +6.4] | +1.4 (without Infiltration - Portscan) |
| Detector minus same reviews nearest the threshold, spread evenly | +4.6 [+1.0, +8.3] | +2.9 (without Infiltration - Portscan) |

What the reviews hit, and what they are worth when 5 of them cost as much as one missed attack:

|  | Reviews (share of events) | Attacks / attempted / other normal among them | Net missed attacks avoided per 1,000 events | Share of events reviewed while no attack runs |
|---|---|---|---|---|
| Same reviews nearest the threshold, same time | 34,637 (3.81%) | 27,612 / 109 / 6,916 | +22.74 [+4.09, +41.48] | 0.09% |
| Same reviews nearest the threshold, spread evenly | 34,637 (3.81%) | 10,256 / 2,357 / 22,024 | +3.66 [-3.72, +10.42] | 4.15% |
| With detector | 34,637 (3.81%) | 33,433 / 2 / 1,202 | +29.14 [+7.63, +49.09] | 0.09% |

The classifier raises an alarm on 0.18% of the normal events of these days.

The detector

- finds more than both kinds of reviews nearest the threshold: **no**
- still does without the attack that helps it most: yes
- its reviews are worth their cost: yes

Minutes from the first event of an attack to the first one that is found:

| Attack | Classifier alone | Same reviews nearest the threshold, same time | Same reviews nearest the threshold, spread evenly | With detector |
|---|---|---|---|---|
| Web Attack - Brute Force | 0.0 | 0.0 | 0.0 | 0.0 |
| Web Attack - XSS | 0.0 | 0.0 | 0.0 | 0.0 |
| Web Attack - SQL Injection | 0.0 | 0.0 | 0.0 | 0.0 |
| Infiltration - Portscan | 67.7 | 0.0 | 0.0 | 0.0 |
| Infiltration | 34.6 | 11.5 | 9.5 | 9.5 |
| Botnet | 24.1 | 24.1 | 24.1 | 20.9 |
| Portscan | 18.6 | 0.1 | 0.0 | 0.0 |
| DDoS | 0.0 | 0.0 | 0.0 | 0.0 |

Mean share found with other settings; each row changes one of them:

| Detector | Classifier may flag | Detector may flag | Cap | Classifier alone | Same reviews nearest the threshold, same time | Same reviews nearest the threshold, spread evenly | With detector | Events reviewed |
|---|---|---|---|---|---|---|---|---|
| Both parts (chosen) | 0.1% | 0.10% | 5% | 51% | 59% | 57% | 61% | 3.81% |
| Both parts (chosen) | 1.0% | 0.10% | 5% | 70% | 76% | 71% | 77% | 2.86% |
| Both parts (chosen) | 0.1% | 0.05% | 5% | 51% | 58% | 57% | 60% | 3.57% |
| Both parts (chosen) | 0.1% | 0.20% | 5% | 51% | 60% | 57% | 62% | 3.99% |
| Both parts (chosen) | 0.1% | 0.50% | 5% | 51% | 60% | 57% | 62% | 4.07% |
| Both parts (chosen) | 0.1% | 0.10% | 2% | 51% | 56% | 55% | 59% | 1.61% |
| Both parts (chosen) | 0.1% | 0.10% | 10% | 51% | 63% | 58% | 65% | 7.26% |
| Unusual combination only | 0.1% | 0.10% | 5% | 51% | 60% | 57% | 59% | 3.93% |
| Extreme values only | 0.1% | 0.10% | 5% | 51% | 53% | 52% | 57% | 1.40% |
| Isolation forest | 0.1% | 0.10% | 5% | 51% | 52% | 51% | 56% | 0.08% |

Choice of the detector on Tuesday and Wednesday, each unknown to models trained on the other days: share of the attack events flagged at 0.1% of normal events. The last column has the same for the test days and had no part in the choice:

| Detector | Mean | DoS Slowloris | DoS Slowhttptest | DoS Hulk | DoS GoldenEye | Heartbleed | FTP-Patator | SSH-Patator | Normal events flagged | Mean on Thursday and Friday |
|---|---|---|---|---|---|---|---|---|---|---|
| Both parts (chosen) | 91% | 98% | 91% | 92% | 98% | 100% | 100% | 59% | 0.20% | 39% |
| Unusual combination only | 80% | 99% | 93% | 95% | 98% | 3% | 100% | 71% | 0.25% | 38% |
| Extreme values only | 25% | 1% | 0% | 58% | 14% | 100% | 0% | 0% | 0.12% | 11% |
| Isolation forest | 16% | 0% | 3% | 0% | 7% | 100% | 0% | 0% | 0.11% | 5% |

Scoring 256 events on one thread takes 0.1 ms (p99 0.2 ms) with the classifier alone and 2.0 ms (p99 2.1 ms) with the detector.

_Source: `results/e9_unknown_attacks.json`, run `2026-12-26T02-43-57Z_e9_unknown_attacks`, git `4af56e2`, hardware: Apple M4, 10 logical CPUs, 16 GB._
<!-- results:e9_unknown_attacks:end -->

### E10 Questions about groups of events (CICIDS2017)

How many answers does it save to ask once about near-identical events, and how many decisions does a
shared answer spoil? E10 compares five ways to group the events just below the threshold, and a daily
limit in questions with the one in events. It uses Monday to Wednesday only. The grouping rule was made
on these days, so this is not a test. The rules for the choice are fixed in `docs/review-groups.md`.
Reproduce with `make eval-e10`.

The way in use, same sizes, needs one question for 28 events and decides 0.096% of them wrongly. That is
only just inside the limit of 0.1%, and the interval reaches 0.28%. Grouping by addresses fails, because
normal traffic and attacks pass between the same hosts.

Both conditions for the limit in questions hold, so it stays (D-049): 386 answers a day instead of 7,136,
and 59% of an unknown attack found instead of 55%, a difference of 3.9 points [+0.8, +7.4]. The price is
that a mistake counts for a whole group. With reviewers who are wrong about one question in ten, 19% of
the events are decided wrongly, against 10% when every event has an answer of its own.

<!-- results:e10_review_groups:start -->
**Tuning days, not a test.** 1,190,339 events of Monday to Wednesday, each day reviewed by models of the other two, mean over 5 seeds. 47,675 events lie just below the threshold. Reviewers are right about the event that asks. Questions per day without a limit, with a 95% interval over blocks of time and seeds, and what a shared answer spoils:

| Near-identical events have in common | Monday | Tuesday | Wednesday | Events per question | Decided wrongly | Attacks answered as normal |
|---|---|---|---|---|---|---|
| Every event alone | 3,614 [2,939, 4,488] | 3,023 [2,617, 3,553] | 41,039 [6,877, 108,169] | 1.0 | 0.00% [0.00%, 0.00%] | 0 |
| Same score | 1,322 [1,181, 1,465] | 1,245 [1,085, 1,401] | 895 [655, 1,200] | 13.8 | 0.58% [0.09%, 2.51%] | 91 |
| Same addresses | 1,231 [1,054, 1,420] | 1,009 [866, 1,158] | 266 [189, 366] | 19.0 | 12.19% [3.34%, 35.52%] | 4,763 |
| Same sizes (in use) | 651 [562, 749] | 664 [556, 773] | 390 [258, 570] | 28.0 | 0.10% [0.03%, 0.28%] | 40 |
| Sizes and addresses | 1,699 [1,456, 1,951] | 1,505 [1,322, 1,688] | 618 [445, 838] | 12.5 | 0.01% [0.00%, 0.03%] | 4 |

Chosen: same sizes, with the fewest questions among the ways that decide at most 0.1% of these events wrongly.

What a limit on the work of a day leaves. With a limit in questions a day begins with room for 50, and its events bring more:

| Limit | Answers a day (Monday / Tuesday / Wednesday) | Events decided | Mean share of an unknown attack found | Difference to the limit in events (points) | Net missed attacks avoided per 1,000 events | Decided wrongly |
|---|---|---|---|---|---|---|
| Classifier alone | 0 / 0 / 0 | 0 | 46% |  | +0.00 [+0.00, +0.00] | 0.00% |
| 5% of the events, each alone | 3,602 / 3,009 / 14,796 | 21,407 | 55% |  | +4.72 [-1.40, +10.83] | 0.00% |
| One question per 500 events | 642 / 633 / 390 | 47,591 | 60% | +4.4 [+1.0, +8.3] | +29.75 [+1.79, +74.13] | 0.10% |
| One question per 1,000 events | 421 / 371 / 365 | 44,725 | 59% | +3.9 [+0.8, +7.4] | +28.69 [+1.85, +72.55] | 0.10% |
| One question per 2,000 events | 235 / 210 / 289 | 40,062 | 57% | +2.0 [-0.4, +4.8] | +27.04 [+1.61, +68.40] | 0.08% |

One question per 1,000 events, compared with the limit in events:

- needs fewer answers on every day: yes
- finds no less of the unknown attacks: yes

| Attack (events) | Classifier alone | 5% of the events, each alone | One question per 1,000 events |
|---|---|---|---|
| FTP-Patator (3,972) | 100% | 100% | 100% |
| SSH-Patator (2,961) | 100% | 100% | 100% |
| DoS Slowloris (3,859) | 16% | 31% | 36% |
| DoS Slowhttptest (1,740) | 35% | 50% | 49% |
| DoS Hulk (158,468) | 0% | 5% | 20% |
| DoS GoldenEye (7,567) | 66% | 92% | 100% |
| Heartbleed (11) | 2% | 9% | 9% |

Reviewers who are always right / wrong 10% of the time:

| Limit | Mean share found | Decided wrongly |
|---|---|---|
| 5% of the events, each alone | 55% / 54% | 0.00% / 9.92% |
| One question per 1,000 events | 59% / 58% | 0.10% / 19.40% |

Other values of the rule, one at a time and without a limit:

| Rule | Questions on all days | Decided wrongly |
|---|---|---|
| In use | 1,705 | 0.10% |
| A range spans a factor of 2 | 2,921 | 0.00% |
| A range spans a factor of 16 | 979 | 2.76% |
| A pause of 10 minutes ends a group | 3,091 | 0.02% |
| A pause of 1440 minutes ends a group | 1,164 | 0.14% |
| Asks again at 100 times the size | 1,529 | 0.31% |
| Never asks again | 1,487 | 0.51% |

Which events near the threshold go to review, when at most 5% of a day do:

| Events that go to review, each alone | Share of events | Attacks among them | Net missed attacks avoided per 1,000 events | Mean share of an unknown attack found |
|---|---|---|---|---|
| Up to the score that 0.3% of normal events reach | 0.57% | 57% | +2.13 [-0.38, +8.07] | 53% |
| As many reviews, nearest the threshold and spread evenly | 0.57% | 32% | +0.69 [-0.74, +3.02] | 56% |
| Up to the score that 0.5% of normal events reach | 1.01% | 49% | +2.97 [-0.89, +9.10] | 53% |
| As many reviews, nearest the threshold and spread evenly | 1.01% | 29% | +0.90 [-1.45, +3.90] | 60% |
| Up to the score that 1.0% of normal events reach | 1.80% | 46% | +4.72 [-1.40, +10.83] | 55% |
| As many reviews, nearest the threshold and spread evenly | 1.80% | 28% | +1.43 [-2.59, +5.67] | 64% |
| Up to the score that 2.0% of normal events reach | 2.75% | 33% | +3.67 [-3.25, +10.79] | 59% |
| As many reviews, nearest the threshold and spread evenly | 2.75% | 21% | +0.41 [-4.50, +5.59] | 65% |
| Up to the score that 5.0% of normal events reach | 4.26% | 21% | +0.32 [-6.73, +7.74] | 68% |
| As many reviews, nearest the threshold and spread evenly | 4.26% | 16% | -1.79 [-7.75, +4.58] | 65% |
| The highest 1% of the last ten minutes | 1.08% | 18% | -0.25 [-1.94, +2.07] | 59% |
| The highest 5% of the last ten minutes | 4.18% | 19% | -0.48 [-7.13, +6.52] | 67% |

_Source: `results/e10_review_groups.json`, run `2026-12-26T17-27-04Z_e10_review_groups`, git `c56291e`, hardware: Apple M4, 10 logical CPUs, 16 GB._
<!-- results:e10_review_groups:end -->

## Design decisions

`DECISIONS.md` records each significant choice with its alternatives. The main ones:
asynchronous retraining through a Prefect deployment (D-007), leased idempotency claims (D-003),
alias-based serving and rollback (D-005), Redis for window state instead of a JVM stream processor
(D-014), a partitioned-parquet offline store behind the Feast `PushSource` (D-006), one stored
decision per event (D-031, D-039), retraining on labelled errors with an explanation per traffic type
(D-028, D-038), a trial that compares ranking and served decisions (D-030, D-037), a segment hold
that sends the suspicious part of the traffic to review (D-033, D-040), a detector for unknown attacks
that was tested and switched off (D-044, D-046), reviews just below the threshold in its place
(D-047), and one answer for a group of near-identical events (D-048, D-049).

## Limitations

- The first version reported 98% precision at 99% recall. No run or split reproduces that figure, so
  it is not used. E1 reports precision at recall 0.99 for every protocol.
- The initial champion is the only model that serves without passing the gate, because there is no
  incumbent to compare it against.
- The tree count (100) comes from a validation-only rule, but the analysis behind it used per-family
  recall on the test days, so E1's test numbers are not fully independent (DECISIONS D-019).
- With `drift_signals`, shadow pairs are held in the rollout controller's memory; a restart during
  shadow evaluation restarts the collection. The label-driven strategies read them from the log.
- Idempotency keys expire after 48 h, so a replay older than that can be scored again.
- Window state in Redis expires on wall-clock TTLs, so a replay much slower than real time can
  expire window members early.
- Kyoto features are discretized by AnoShift, so PSI bins collapse onto those levels; the 2006
  subset is dominated by attacks.
- E2 runs offline on shuffled base segments and uses event-count windows for both datasets; live
  Kyoto monitoring uses calendar months.
- The label-driven strategies need labels. Without them only the drift signals and the holds that a
  surge starts react.
- They judge the model once per day of event time, so a break is acted on the next day at the
  earliest, also on a source with far more events per day than Kyoto.
- They promote right after a won trial, without a canary stage. A model that fails in serving is seen
  in shadow, where it gives no answers and cannot win.
- The live services take the same decisions as the offline replay in a test that runs them in one
  process. How they behave over a full stream on the Compose stack has not been measured.
- Kubernetes runs the drift-signal strategy, because the chart has no Postgres.
- Without labels, the segment hold sees only traffic that is new or grows fast. It cannot see a
  change inside a large segment, for example attacks that start to look like the normal traffic of
  that segment. Such a change is found only when labels arrive.
- The segment hold is tuned and judged with reviewers who are always right and answer by the next
  day. E7 and E8 also report it for reviewers who are wrong 10% of the time or need 3 days.
- An unknown attack that scores like normal traffic passes until its labels arrive or its part of the
  traffic surges. In E9 neither the detector nor the reviews nearest the threshold find more than 10%
  of the botnet's events.
- The reviews just below the threshold have had no test of their own yet (D-047).
- E9 covers eight attacks on two days of one laboratory network, and these days had been seen before.
- A flood of near-identical events costs a few questions, but many different events near the threshold
  can still use up the questions of a day (D-049). A wrong answer about a group spoils up to ten times
  the events that the reviewer could see.
- The rule that groups events was found on three days of one laboratory network, whose attack tools send
  very uniform traffic. How well it works elsewhere has not been measured.
- Verdicts are not used as labels. An unknown attack reaches the classifier only when its labels arrive.
- Reviewers share one token, and the name they give is not verified. The review queue has an API and a
  command line, no web page yet.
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
