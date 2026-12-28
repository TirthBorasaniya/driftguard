# DriftGuard

DriftGuard scores network flows from Kafka, stores one decision per event, and compares it with the label
that arrives later. When the labelled errors pass a limit, it names the traffic type behind them and
trains a new model. That model serves only after it has beaten the current one on the same live events.
Until then the suspicious part of the traffic goes to people, who answer on a review screen.

- **One decision per event.** A consumer that crashes and scores a batch twice leaves one decision per
  event in the log.
- **Changes with evidence.** Every retraining, promotion, and hold is stored with the numbers behind it.
- **A trial before every change.** A candidate answers in shadow and has to win on ranking, recall, or
  wrong decisions without losing on another one. The replaced model stays in shadow for 14 days and comes
  back if it is better after all.
- **People where the model is weak.** They see parts of the traffic in which errors pile up, and events
  just below the threshold. Near-identical events share one question.
- **Rules that have to prove themselves.** A reviewer can write a rule. It runs over past traffic, is checked
  silently on live traffic, and then decides a share of the events that meet it.

It runs on two public datasets: Kyoto 2006+, ten years of honeypot traffic that changes slowly and
sometimes abruptly, and CICIDS2017, five days of a laboratory network whose attacks differ from day to day.

## Results at a glance

<!-- results:summary:start -->
| Question | Result | Experiment and data |
|---|---|---|
| Does retraining on labelled errors keep the model useful? | Mean monthly ROC-AUC **0.984**, never retrained **0.718**, retrained every month 0.983. Recall at 1% false alarms **0.889**, **0.196**, and 0.887 | E6: Kyoto 2011 to 2015, 7.8 million events, 5 seeds |
| Do the reviews find real errors? | **80%** of the reviews that the segment hold asked for found a wrong decision, **40%** of as many reviews nearest the threshold | E6: same events, recovery policy |
| Does it name the cause of a break? | The right traffic type in **86%** [82%, 89%] of 360 injected breaks; with the default strategy in 84% [80%, 87%] of 360 others | E7: recovery policy; E8: default strategy |
| How does the default strategy do on breaks that no earlier run had used? | 63.0 wrong decisions per 1,000 events in the 30 days after a break, 70.4 without the segment hold (-7.4 [-8.3, -6.6]) | E8: 360 injected breaks with unused seeds |
| What does one answer for similar events save? | 386 answers a day instead of 7,136, with 0.10% of the events decided wrongly | E10: CICIDS2017, Monday to Wednesday, the days on which the rule was made |
| Does a detector find more of the unknown attacks? | Not clearly: 61% of their events, as many reviews nearest the threshold 59% (+2.2 [-1.5, +6.4] points). It is switched off | E9: CICIDS2017, Thursday and Friday |

_Source: `results/e6_recovery.json` (git `2a2bfae`), `results/e7_injected_breaks.json` (git `550bfec`), `results/e8_default_strategy.json` (git `adf926f`), `results/e10_review_groups.json` (git `c56291e`), `results/e9_unknown_attacks.json` (git `4af56e2`)._
<!-- results:summary:end -->

None of these runs is an untouched test. [Results](#results) says what each number means and what it does
not.

## Architecture

```mermaid
flowchart LR
  R[Replay producer] -->|flows, delayed labels| K[(Kafka)]
  K --> C[Scoring consumer]
  C -->|features| S[Serving router: champion, shadow]
  S -->|scores| C
  C -->|predictions| K
  K -->|predictions, labels| W[Decision writer]
  W --> D[(Postgres: decision log)]
  D --> O[Orchestrator: strategy, trial, segment hold]
  O -->|held parts| X[(Redis)]
  X --> C
  O -->|training run| P[Prefect worker]
  P --> L[(MLflow: models)]
  O -->|which model serves| L
  L --> S
  D <-->|questions, answers, rules| V[Review service: screen and API]
  V -->|rules| X
  K --> M[Monitor: drift signals]
  M -->|drift events| K
```

The stack has 14 services. Two more run on demand.

| Service | Role | Port |
|---|---|---|
| `kafka` | Event log, one broker in KRaft mode | 9092 |
| `schema-registry` | Avro schemas with backward compatibility | 8081 |
| `redis` | Online features, idempotency keys, windows of the stream features, held parts, rules, running groups | 6379 |
| `postgres` | Decision log: decisions, labels, reviews, rules, accounts, state of the strategy | not published |
| `mlflow` | Model versions and the aliases that say which one serves | 5001 |
| `prefect-server` | Schedules training runs | 4200 |
| `prefect-worker` | Runs them, outside the scoring path | not published |
| `serving` | Scores with ONNX Runtime: champion, shadow model, canary | 8001 |
| `consumer` | Validates, removes duplicates, computes stream features, scores, checks rules, and marks events for review; a thread of it is the decision writer | 9101 |
| `monitor` | Drift signals over windows of the traffic | 9102 |
| `orchestrator` | Judges the model, starts trainings and trials, holds parts of the traffic, ends rules | 9103 |
| `reviews` | Review screen and its API | 8002 |
| `prometheus` | Metrics and alerts | 9090 |
| `grafana` | Dashboards | 3000 |
| `producer` (on demand) | Replays a dataset with delayed labels | not published |
| `bootstrap` (on demand) | Creates topics and registers the first model | not published |

Every port is bound to this machine. Scoring waits for neither the database nor a training run: while
Postgres is down, predictions stay in Kafka. The strategy saves its state and its actions in one
transaction per step, so a crash repeats a step and never a promotion. The offline experiments run the
strategy classes of the live services, and a unit test requires the same decisions from both.

[docs/architecture.md](docs/architecture.md) explains each part, and [DECISIONS.md](DECISIONS.md) records
the choices with their alternatives.

## Review screen

The pictures show the synthetic traffic of the demo. A burst of 1,200 similar attacks has a score just below
the threshold and waits for one answer:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/review-screen-dark.png">
  <img src="docs/images/review-screen-light.png" alt="The review screen: open questions on the left, and for a group of 1,191 similar events its values next to the usual ones, its history, examples, and the three answers">
</picture>

- **Why it waits.** The score with both limits, the values of the group next to the usual ones of normal
  traffic, what happened so far, and up to three examples.
- **How the system does.** The model in service, its errors on labelled events with their limits, the last
  drift event, a running trial, and held traffic.
- **Three answers.** Attack, normal, and not sure, by click or by the keys A, N, and S. An answer also
  counts for later events of the group. When the group has grown tenfold, it asks again. An answer can be
  changed; the log keeps both.
- **Accounts.** A reviewer answers and writes rules, a viewer only reads. Every answer carries the name of the
  account, and nobody can change a model from here.

After the answer all events of the group are decided, and the screen shows who gave it:

![The same group after the answer: all 1,201 events are decided, the history names both reviewers, and the answer can be changed](docs/images/review-screen-answered.png)

The page follows the light or dark setting of the system and works with the keyboard alone. On small
screens it shows the list and the question one after the other. Other systems read the final decisions from
the same service with `GET /decisions?after=`.

### Rules

An answer decides about one group of events. When a reviewer knows more than that, for example that a kind of
traffic is normal, they write a rule: up to five conditions on inputs of the model, and a decision.

1. **Past.** The rule runs over up to 28 past days. The page shows how many of its hits were right, wrong, or
   not known, and on how many of them the model had said the same.
2. **Silent.** It is checked on live traffic and decides nothing, and the same numbers are counted again.
3. **Share.** It decides 1%, 10%, 50%, or 100% of its hits. One reviewer can go up to 10% after 3 silent days
   with few wrong hits. Anything else takes a second reviewer.
4. **End.** After 14 days, unless somebody lets it go on, or when too many of its newest known hits were wrong.

A rule that was written while the demo ran: the new UDP traffic is normal. It has been right about all 809
events on which the model raised an alarm, and it decides 10% of its hits.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/rules-dark.png">
  <img src="docs/images/rules-light.png" alt="The page about rules: four rules on the left, and for a live one its hits, how many of them were right, the same per day, and the buttons for the share that it decides">
</picture>

A person's answer counts before a rule, and a rule before the model. The model is still judged by its own
decisions, so a rule cannot hide that it gets worse. [docs/runbook.md](docs/runbook.md#rules) has the limits
and the API, and D-056 the reasons.

## Running it

You need Docker with Compose v2, GNU make, and [uv](https://docs.astral.sh/uv/). The stack is sized for
about 10 GB of free memory, which is an estimate and has not been measured.

```bash
make setup
make up
make demo
make account NAME=ana ROLE=reviewer
```

1. `make setup` installs the Python environment and writes `.env` with generated secrets.
2. `make up` downloads CICIDS2017 if it is missing (344 MB), fits its data-quality bounds once, builds the
   image, and starts the services.
3. `make demo` trains a first model on synthetic traffic and plays twelve days. New normal traffic appears,
   raises false alarms, is held, and is learned by a new model. The next morning brings the burst
   ([docs/demo.md](docs/demo.md)).
4. `make account` asks for a password. Then open http://localhost:8002 and answer the burst.

| Task | Command |
|---|---|
| List the accounts, remove one | `make accounts`, `make account-remove NAME=ana` |
| Open questions on the command line | `make reviews` |
| Put the previous model back into service | `make rollback DATASET=cicids2017` |
| Follow the logs, stop the stack | `make logs`, `make down` |
| Python: lint, unit tests | `make lint`, `make test` |
| Review screen: lint, types, tests (needs Node 26) | `make web-check` |
| Tests against the running stack | `make test-integration` |
| Every test that needs Docker, on a new stack (deletes the data of the present one) | `make docker-test` |

[docs/runbook.md](docs/runbook.md) covers alerts, failures, and settings.

### Reproducing the results

`make download-kyoto` and `make download-cicids` fetch the data. Run an experiment from a clean checkout,
because its results file names the commit.

| Experiment | Command |
|---|---|
| E8 default strategy, and the diagnostic replay | `make eval-e8`, `make eval-e8-diagnostic` |
| E9 detector for unknown attacks | `make eval-e9` |
| E10 questions about groups | `make eval-e10` |
| E6 and E7 recovery policy | `make eval-e6-tune`, `make eval-e7`, `make eval-e6`, each at the commit that its results file names; the last two refuse the present configs |

`make results-check` compares every table in this file and in [docs/results.md](docs/results.md) with the
results files. CI runs the same check.

## Results

### What these numbers are

- **The years had been seen.** Kyoto 2011 to 2015 had been looked at while the strategies were designed. The
  settings were chosen on 2008 to 2010 and frozen before the run. E6 is therefore an evaluation on known
  years and not an untouched test. The days of CICIDS2017 had been seen as well.
- **E6 ran before a fix.** In August 2014 the recovery policy promoted a model whose threshold missed most
  attacks until it was replaced ten days later. The day that had set this threshold was the busiest one of
  a new kind of traffic, and the model had not learned from it. Since then one hour in five is held out
  instead of one day in five (D-036), and a trial also compares the decisions at the thresholds in use
  (D-037). The ROC-AUC of 0.984 comes from before this fix. The later replay with the fix is a diagnostic,
  because these years had suggested it.
- **When labels were available.** In the replays the label of an event arrives 2,000 to 10,000 events after
  it, drawn at random per seed. At the mean rate of these years that is half a day to a little more than two
  days. Monitoring, training, and trials read only labels that have arrived.
- **The test for that.** `test_no_arm_uses_anything_from_the_future` in
  `tests/unit/test_recovery_replay.py` replaces every event and label after a cut-off date and requires
  identical scores, decisions, reviews, models, and actions before it, for every strategy of the
  comparison. It runs the replay code of E6 on a synthetic stream.
  `test_labels_are_read_only_after_they_arrive` checks the arrival times themselves.

A wrong decision is a false alarm or a missed attack. Intervals cover 95%. The rules of each experiment were
committed before its run:
[strategies](docs/evaluation-protocol.md), [unknown attacks](docs/unknown-attacks.md), and
[groups](docs/review-groups.md). [docs/results.md](docs/results.md) has every table.

### Retraining on five years of traffic (E6)

<!-- results:strategies:start -->
| Retraining | ROC-AUC | Recall at 1% false alarms | Normal events with an alarm | Attacks caught | Model changes |
|---|---|---|---|---|---|
| Never retrained | 0.718 | 0.196 | 40.1% | 75.4% | 0 |
| Every month, always deployed | 0.983 | 0.887 | 4.5% | 93.1% | 60 |
| On labelled errors | 0.984 | 0.889 | 4.3% | 93.4% | 63 |
| Recovery policy | 0.981 | 0.883 | 3.4% | 92.3% | 28 |
| _On labelled errors, after the fix (diagnostic)_ | 0.983 | 0.894 | 4.3% | 94.2% | 75 |

Means of 60 monthly values over 5 seeds, in the last row over 3. Alarms and caught attacks are those at the threshold in use. Compared with retraining every month, retraining on labelled errors differs by +0.0007 [-0.0006, +0.0051] in ROC-AUC and +0.0024 [-0.0032, +0.0116] in recall, a tie by the margins of the protocol.

| ROC-AUC per year | 2011 | 2012 | 2013 | 2014 | 2015 |
|---|---|---|---|---|---|
| Never retrained | 0.981 | 0.958 | 0.787 | 0.502 | 0.365 |
| On labelled errors | 0.998 | 0.999 | 0.997 | 0.961 | 0.965 |

_Source: `results/e6_recovery.json` (git `2a2bfae`), `results/e8_diagnostic.json` (git `adf926f`)._
<!-- results:strategies:end -->

By 2015 the model that is never retrained ranks worse than chance. Retraining on labelled errors repairs
that, and so does retraining every month. The recovery policy needs less than half of the model changes and
catches fewer attacks. Retraining on labelled errors with the segment hold is the default (D-038).

### What reviews find

The segment hold sends a part of the traffic to people when it surges, or when labels show most of the wrong
decisions in it, at most 5% of a day. The comparison spends as many reviews on the events nearest the
threshold.

<!-- results:reviews:start -->
| Reviews that found a wrong decision | Segment hold | As many nearest the threshold |
|---|---|---|
| Recovery policy, 2011 to 2015 (E6) | 80% | 40% |
| Default strategy, 2011 to 2015 after the fix (diagnostic) | 76% | 42% |
| Default strategy, 440 scenarios with unused seeds, 360 with a break (E8) | 65% | 41% |

_Source: `results/e6_recovery.json` (git `2a2bfae`), `results/e8_diagnostic.json` (git `adf926f`), `results/e8_default_strategy.json` (git `adf926f`)._
<!-- results:reviews:end -->

The first row was measured with the recovery policy and before the fix, and so were the causes named in E7.

### One answer for similar events (E10)

<!-- results:groups:start -->
| Limit on the work of reviewers | Answers a day | Share of an unknown attack found | Events decided wrongly | The same if 10% of the answers are wrong |
|---|---|---|---|---|
| 5% of the events of a day, each with an answer of its own | 7,136 | 55% | 0.00% | 9.9% |
| One answer per group, one question per 1,000 events | 386 | 59% | 0.10% | 19.4% |

The share found differs by +3.9 [+0.8, +7.4] points. Without a limit the rule needs one question for 28 events and decides 0.096% of them wrongly [0.03%, 0.28%]. The protocol allows 0.1%.

_Source: `results/e10_review_groups.json` (git `c56291e`)._
<!-- results:groups:end -->

The limit in questions stays, because it needs fewer answers on each day and finds no less of the unknown
attacks. The rule was made on these three days, so this is no test of it. The last column shows its price:
a mistake counts for the whole group.

### Unknown attacks (E9)

DriftGuard has a detector that learns from normal traffic only, and it is **switched off**. Its protocol set
three conditions before the run. The first one asked it to find more than as many reviews of the events
nearest the threshold, and the result does not show that.

<!-- results:detector:start -->
| Added to the classifier | Share of an unknown attack found |
|---|---|
| Nothing | 51% |
| As many reviews nearest the threshold, spread evenly over the day | 57% |
| As many reviews nearest the threshold, in the same minutes | 59% |
| Reviews of what the detector flags | 61% |

Mean over 8 attacks and 5 seeds, 909,632 events. The detector is ahead of the reviews in the same minutes by +2.2 [-1.5, +6.4] points, and that interval includes zero.

_Source: `results/e9_unknown_attacks.json` (git `4af56e2`)._
<!-- results:detector:end -->

A unit test lets a source use the detector only if the results file says that all conditions hold (D-046).
On CICIDS2017 events just below the threshold go to review instead (D-047). That rule has had no test of its
own yet.

## Limitations

**Evidence**

- There is no untouched test yet. Both datasets were seen during the design, and the injected breaks are
  real days in random order with one artificial change.
- Every event of the replays gets a label within days. Real systems label fewer events, and later.
- Reviewers in the experiments are right and answer by the next day, unless a table says otherwise.
- The rule that groups events is only just within its limit, and it comes from one laboratory network whose
  attack tools send very uniform traffic.
- No experiment has measured what rules are worth. Tests check that they do what is described above.
- Throughput, latency, autoscaling, and the model quality of the first version have scripts and no committed
  results. This file therefore makes no claim about them.
- Live services and replay make the same decisions in a test that runs them in one process. A full stream
  has not been measured on the Compose stack.

**Behaviour**

- The strategies need labels. Without them only drift signals and holds after a surge react.
- The model is judged once per day of event time, so a break is acted on the next day at the earliest.
- An unknown attack that scores like normal traffic passes until its labels arrive.
- A rule that says "normal" can hide an attack in the same way. A person sees only 1% of what it decides.
- A new model serves right after a won trial, without a canary stage.
- Answers of reviewers are not used as training labels.

**Operation**

- The stack is made for one machine: one Kafka broker, no replication, and plain HTTP. The review screen
  needs TLS in front of it before anybody uses it over a network.
- The Kubernetes chart runs the earlier strategy, which retrains on drift signals. It has no Postgres and no
  review screen.

## Repository

| Path | Contents |
|---|---|
| `src/driftguard` | Services, strategies (`recovery`), decision log and review API (`decisions`), rules of reviewers (`rules`), experiments (`benchmark`) |
| `web` | Review screen: React, TypeScript, Vite |
| `configs` | Settings of the services, sources, and experiments |
| `results` | One JSON file per experiment |
| `tests` | Unit tests, and integration and end-to-end tests for the running stack |
| `deploy/k8s` | Helm chart and kind cluster |
| `docs` | Architecture, runbook, demo, protocols, results |

The code is under the MIT license ([LICENSE](LICENSE)). The datasets are not part of the repository: Kyoto
2006+ in the version of [AnoShift](https://github.com/bit-ml/AnoShift), and the
[improved CICIDS2017](https://intrusion-detection.distrinet-research.be/CNS2022/) of DistriNet.
