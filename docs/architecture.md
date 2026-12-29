# Architecture

DriftGuard separates scoring, monitoring, retraining, and rollout so that none of them can slow or
break another. This document explains why each component exists and which guarantee it backs.

## Data flow

1. The **replay producer** emits flows to `flows.<dataset>.v1` in event-time order, and each flow's
   label to `labels.<dataset>.v1` after a delay measured in events. Flows carry no label.
2. The **scoring consumer** (group `driftguard-scoring`, manual commits, cooperative-sticky
   assignment) decodes, validates, claims idempotency keys, computes stream features, writes Feast
   rows, calls the serving router, checks the rules that reviewers have written, marks events of held
   parts and events just below the threshold for review, and produces `predictions.v1`. It commits offsets
   only after the predictions are flushed.
3. The **serving router** scores batches with ONNX Runtime. In shadow mode the challenger scores
   the same batch through `/score/shadow`; in canary mode a SHA-256 hash of the event id sends a
   fixed share to the challenger.
4. The **decision writer**, a thread of the consumer service with a consumer group of its own, copies
   predictions and labels into Postgres and commits its offsets after the transaction.
5. The **orchestrator** runs the retraining strategy. For every finished day of event time it reads the
   labelled decisions, judges the serving model or a running trial, asks for a training run when the
   errors are past a limit, and moves MLflow aliases. The segment hold beside it publishes the parts
   of the traffic that go to review, and rules that are over or wrong too often end here.
6. The **training flow** builds the newest labelled window, validates it, trains, sets the threshold on
   the scores of the exported model, and registers the version. It decides nothing.
7. The **review service** lists the questions that wait for a person, takes the answers, and reports the
   final decision of an event, one by one or as a feed. It also shows what serves, what is held, how
   good the model is on labelled events, and the latest drift events. Reviewers also write rules here and
   see what these have met. People use the service through the review screen, a page that it serves
   itself, and other systems through its API.
8. The **monitor** reads flows, predictions, and labels, closes windows, computes drift signals, and
   emits `drift.events`. They are recorded; with the `drift_signals` strategy they also start a
   retraining, and the rollout controller then runs a PR-AUC gate and the canary stage.

## Why each service

| Service | Why it exists | Guarantee it backs |
|---|---|---|
| Kafka | Durable ordered log; consumers resume after a crash | At-least-once processing |
| Schema Registry | Versioned Avro contracts with BACKWARD compatibility | Safe schema evolution |
| Redis | Shared low-latency state: Feast online store, idempotency keys, window state, rollout and pause flags, held parts, rules, running groups, and daily counters | Effectively-once scoring, stream features |
| Postgres | Exact state that must survive a crash: decisions, labels, reviews, rules, the strategy's state and its actions | One decision per event, no repeated or forgotten step |
| Consumer | Scoring path with no training code and no blocking on retraining | Throughput during retraining |
| Serving router | Alias-based model loading, shadow and canary routing, admin API | Gated promotion, one-command rollback |
| Monitor | Windowed signals and a versioned policy | Drift detection with known delay and false-alarm rate |
| Orchestrator | Retraining strategy, trials, segment hold, end of rules | No model serves without winning a trial |
| Review screen and API | One place for people to decide what the model should not | Every answer is kept with the name of who gave it, and one counts per event |
| Prefect server and worker | Runs training outside the scoring path with a concurrency limit | Bounded retraining |
| MLflow | Registry with aliases, tags, and run history | Reversible model changes |
| Prometheus and Grafana | Metrics, alerts, dashboards, and the canary guardrail queries | Observability |

## How each part works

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
in which labels show most of the wrong decisions is held at once. Only what the serving model decided
counts, because the score bands of another one mean something else. Held events are marked in their
prediction and wait in the review queue, at most 5% of a day, while the rest is scored as usual. Good
verdicts or a new model end the hold.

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
  event id, checked against p99 latency, error rate, and positive-rate guardrails. It is the older mode,
  which the Kubernetes chart runs (D-059).

## Training-serving consistency

The consumer writes each event's features to the Feast online store and appends the same rows to
date-partitioned parquet, stamped with the flow's event time. Training reads them back with
point-in-time joins, so a model trains on the values it would have seen at serving time. Behavioral
features follow the same path through a `PushSource`.

## Idempotency

A claim is `SET dg:seen:{event_id} pending:<owner> NX EX 120`. After the prediction is flushed the key
becomes `1` with a 48 h TTL. A redelivered event is a duplicate when its key is `1`; a pending key
whose lease expired is reclaimed, so events claimed by a crashed consumer are scored by its
successor. Idempotency keys absorb redelivery after a rebalance, which is what makes lag-based
autoscaling safe.

## One decision per event

A consumer that dies after publishing a batch and before marking it done scores that batch again, and
by then another model may serve. Both predictions have the event id as their key, so they are in the
same partition in the order in which they were published. The decision writer inserts with a unique key
on the event id and keeps the first one, together with its label and its place in the review queue.
Strategy, trials, and reviews read the log, so a repeat cannot count twice.

The consumer never waits for Postgres. While the database is down, the writer repeats its batch, and
predictions stay in Kafka up to the size limit of the topic.

## A step of the strategy

1. **When.** The writer notes the newest event time and label time that each partition has delivered.
   A day is finished once every partition has passed it, or the newest event is a day ahead.
2. **Decide.** The strategy reads the labels that arrived since its last step, feeds a running trial,
   and decides. If it retrains, it waits until the offline store has the newest labels too, asks for
   the training run of that day, and waits for the result. The hold compares the traffic of the day
   with the days before the model served, and counts verdicts and labelled errors.
3. **Save.** The state after the step, the actions with their evidence, and the used verdicts go into
   Postgres in one transaction.
4. **Reconcile.** Champion alias, threshold, challenger alias, rollout mode, and held parts are brought
   in line with the saved state. The same happens at every start and every few seconds.

A crash before the save repeats the step with the same data; the training run is found by its id. A
crash after it repeats only the last part. A champion that is neither the wanted one nor the one set
last was put there by a person, and the strategy goes on from it.

## Model lifecycle

With a label-driven strategy (`error_triggered` or `recovery`):

```mermaid
stateDiagram-v2
  [*] --> Serving
  Serving --> Trial: errors past a limit, candidate trained, answers in shadow
  Trial --> Serving: candidate loses or is no better
  Trial --> Probation: candidate wins and serves, the replaced model answers in shadow
  Probation --> Serving: 14 days pass, or the replaced model wins and returns
```

With `drift_signals`:

```mermaid
stateDiagram-v2
  [*] --> ChampionOnly
  ChampionOnly --> Shadow: challenger registered
  Shadow --> ChampionOnly: gate declines (alias removed)
  Shadow --> Canary: delta PR-AUC >= 0.01 and CI above 0
  Canary --> ChampionOnly: guardrail breach (rollback)
  Canary --> ChampionOnly: canary passes (challenger becomes champion)
  ChampionOnly --> ChampionOnly: rollback restores previous_champion
```

## Strategies and the segment hold

`driftguard.recovery` holds everything that decides about a model, without any transport:

1. `segments` names the traffic type of an event from columns that the source config lists.
2. `controller` has the strategies. They compare the false-alarm and miss rates of the serving model
   with its limits and explain a change by segment. `ErrorTriggered` retrains at once. The
   `RecoveryController` first waits for a confirmation, then tries a new threshold, and asks a person
   when evidence or time runs out.
3. `trial` compares a candidate with the serving model, and later the replaced model with the new one:
   their ranking, and their decisions at the thresholds in use.
4. `hold` names a suspicious part of the traffic from the mix of segments and scores, which needs no
   labels, or from labelled errors. It releases the part when the verdicts are good or another model
   serves. It changes nothing that the strategy sees.

A strategy talks to its surroundings through a few calls (read labelled decisions, train, score,
deploy). `benchmark.replay` implements them for a recorded stream and `orchestrator.strategy` for the
live services, so E6 to E8 measure the code that runs. See D-028 to D-040 and
`docs/evaluation-protocol.md`.

## Reviews near the threshold

For a source with a `review_budget` the training recipe sets a second limit on the scores that also set
the alarm threshold, and stores both with the model version. The router returns the limit with every
score, and the consumer sends an event that lies between both to review. Held parts and single events
share one daily limit. A held part comes first: its reviews are a sample of the part and the evidence
on which the hold ends. Verdicts on single events are no such sample, so the hold does not see them. See
D-045 and D-047.

## Questions and answers

1. **Place.** `recovery.questions` puts an event that has a reason to be reviewed into a group of
   near-identical ones and says which question of the group covers it. The consumer keeps the running
   groups and the counters of the day in Redis and publishes group, question, and what a reviewer sees
   with the prediction. Groups are off by default, and then every event is a group of its own (D-060).
2. **Store.** The decision writer adds the event to its group in the transaction that stores the
   decision. If the question has an answer already, the event gets it at once.
3. **Answer.** An answer is a new row. It decides every event of the group that waits, and it is refused
   if the group has asked again since the reviewer looked at it.
4. **Follow.** Each transaction that changes decisions gets the next number of its source, and
   `GET /decisions?after=` returns the decisions in that order.

Transactions of a source take turns, so an answer and new events of its group cannot miss each other. A
batch that is scored twice after a crash is stored once, and its groups ask a little earlier. E10 plays
the same rule offline. See D-048 to D-050 and `docs/review-groups.md`.

## Rules of the reviewers

A rule has one to five conditions on inputs of the model, which must all hold, and a decision: attack or
normal. A person's answer counts before a rule, and a rule before the model. `driftguard.rules` takes a rule
through these stages:

1. **Written.** `book` keeps every version in Postgres, and every change with the person who made it. A
   version never changes what it checks. An edit is a new version, which starts from the beginning.
2. **Past.** `record` reads the inputs of whole days from the offline store, one day at a time, and looks up
   the decisions, labels, and answers of the events that meet the rule. Nothing is scored again.
3. **Silent.** The consumer reads the rules from Redis with every batch and stores with each prediction which
   ones the event has met. The model still decides about all of them.
4. **Live.** The rule decides a share of its hits, chosen by a hash of its number and the event id, so a
   larger share contains the smaller one. What a rule has decided does not go to review for its score or for a
   hold. If two live rules disagree about an event, a person is asked, and so is one about 1% of the events
   that rules call normal, as long as the day has room for questions.
5. **Ended.** By a reviewer, in the daily step when more than 20% of its newest known hits were wrong, or 14
   days after somebody has last switched it to silent, changed its share, or renewed it.

- **What counts as right.** A label, or the answer of a person until the label arrives. A hit without either is
  shown as unknown. Hits on which the model says the same are counted apart, because the rule adds nothing
  there.
- **The same events.** Rules read the values that the model was given, and the offline store holds exactly
  these. A silent day and a run over that day therefore find the same events, also for inputs that the
  consumer computes.
- **The model is judged alone.** The log keeps the decision of the model beside that of the rule, and the
  strategy, the trials, and the hold compare labels with the decision of the model only.
- **Publication.** The review service writes the rules to Redis after every change, and the orchestrator does
  so again every few seconds. What was read from the log earlier never replaces newer rules. The consumer does
  not check a rule after its last moment of event time, even if nobody has published its end.
- **Time.** Days of a rule are days of event time, up to the newest event in the log.

See D-056. `configs/rules.yaml` has the limits.

## Review screen

`web/` holds the page: React and TypeScript, built by Vite into static files while the image is built.
The review service serves them next to its API, so there is no other service, and no other origin that
would have to be allowed. `scripts/generate_api_types.py` writes `web/src/api-types.ts` from the OpenAPI
description of the API, and CI fails if the file is not current.

- **Access.** `scripts/account.py` makes accounts in the decision log database, and the person types the
  password. Signing in gives a random token in a cookie that no script can read and no other site sends;
  the database holds hashes of tokens and passwords only. A viewer reads, a reviewer also answers and
  writes rules, and neither can change a model. Scripts send the admin token instead.
- **News.** The page asks for the list and the status every 10 seconds while somebody looks at it. An open
  question stays as it is, so it does not change under the hands of the reviewer. The answer names the
  question number that was shown, and the service refuses it if the group has asked again.
- **Mistakes.** An answer is taken once the question has been on the screen for 0.4 seconds, so a double
  click cannot answer two. An answer can be changed, and the log keeps both.
- **Reach.** Everything works with the keyboard alone and on a phone, and colours follow the light or dark
  setting of the system. No state is told by colour alone.
- **Demo.** `web/demo` starts the same `App` as a static page. `service.ts` answers what the screen asks from
  the made-up data in `data.ts`, inside the browser, and the page's content security policy forbids every
  connection. The visitor is a viewer, so nothing can be answered or written. The image does not contain it.

See D-052, D-053, and D-061.

## Unknown-attack detector

It is switched off for every source: `sources` in `configs/novelty.yaml` is empty (D-046). Models are
then trained without it, and the router ignores a detector that is stored with a model. The code and
the results of E9 stay as a documented experiment. This is how it works for a source that is listed
there.

`driftguard.novelty` learns from normal events only. `detector` has both parts and their thresholds,
and `package` turns them into two files of the registered model version: `novelty.onnx` and
`novelty.json`. Training, promotion, and rollback therefore treat classifier and detector as one.

The router answers `unusual` with a reason or nothing. The consumer sends such an event to review like
one near the threshold, if the classifier passes it and the daily cap has room. E9 calls the function
that decides this in the live stack. See D-044 to D-046 and `docs/unknown-attacks.md`.

## Kubernetes

The same images run on kind. Strimzi runs Kafka in KRaft mode with the topics as `KafkaTopic`
resources. A KEDA ScaledObject scales the consumer deployment from 1 to 6 replicas (the partition
count) on lag with a threshold of 5,000. Serving runs two replicas with a PodDisruptionBudget and a
CPU HPA. ServiceMonitors, a PrometheusRule, and a dashboards ConfigMap come from the same files as
the Compose stack.

The chart is the older mode. It has no Postgres, so it has no decision log, no default strategy, and no
review screen, and it sets `RETRAIN_STRATEGY=drift_signals`. Of all strategies that retrain, this one did
worst in E6 and E11. See D-059.

## Known limits of single parts

- The initial champion is the only model that serves without passing a trial, because there is no incumbent
  to compare it with.
- Idempotency keys expire after 48 h, so a replay older than that can be scored again.
- Window state in Redis expires on wall-clock TTLs, so a replay much slower than real time can expire window
  members early.
- With `drift_signals`, shadow pairs are held in the rollout controller's memory; a restart during shadow
  evaluation restarts the collection. The label-driven strategies read them from the log.
- Kyoto features are discretized by AnoShift, so PSI bins collapse onto those levels; the 2006 subset is
  dominated by attacks.
- Without labels, the segment hold sees only traffic that is new or grows fast. It cannot see a change
  inside a large segment, for example attacks that start to look like the normal traffic of that segment.
- A flood of near-identical events costs a few questions, but many different events near the threshold can
  still use up the questions of a day (D-049).
- A rule can test inputs of the model only. It cannot read the score, the addresses of the hosts, or what an
  earlier event was.
- With `drift_signals` there is no daily step, so a rule that is wrong too often goes on until a reviewer ends
  it or its 14 days are over. Only the review service publishes rules then, after a change.
- Evidently costs about 0.6 s per window at the default sample size, which bounds how fast the monitor can
  close windows on large streams.
- The training flow validates with physical data-quality bounds (finite, non-null, within physical limits).
  Fitted percentile bounds would reject drifted windows, so they are only a reported signal and never gate
  retraining (D-022).
- KSWIN tests one score in 100 because per-event tests fire in nearly every stationary window; it needs
  about 50,000 events before its first test (D-020).
- ADWIN and KSWIN detections stay flagged for the debounce span, so a single detection can emit a drift
  event (D-023).
- Stream features cost about 18 Redis commands per event so that they do not depend on how Kafka splits
  polls (D-011).
