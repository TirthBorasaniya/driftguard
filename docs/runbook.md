# Runbook

## Start and stop

| Task | Command |
|---|---|
| Start the Compose stack | `make up` (downloads the data and fits GX bounds if missing) |
| Add secrets that a newer version needs | `make env` (changes no existing line of `.env`, and names addresses that are not the local stack's) |
| Rebuild the image after a code change | `HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose up -d --build --wait` (`serving` builds it for every service) |
| Create the initial champion | `make bootstrap`, or `make bootstrap-synthetic` for the demo |
| Replay a stream | `make replay ARGS="--mode fixed_rate --rate 500"` |
| Follow logs | `make logs` |
| Stop | `make down` |
| Run every test that needs Docker on a new stack | `make docker-test` (deletes the models, events, and answers of the present one; logs in `logs/docker-test`) |
| Kubernetes, the older mode without review screen (D-059) | `make k8s-up`, `make k8s-down` |

Only one stack runs at a time: `make up` and `make k8s-up` refuse to start while another Compose
project or kind cluster is running.

## Roll back a model

```bash
make rollback DATASET=cicids2017
```

This calls `POST /admin/rollback`, which moves `previous_champion` to `champion` and returns to
`champion_only`. The serving watcher swaps sessions within 10 s. The change is appended to
`results/promotions.jsonl`. It fails with a conflict when no previous champion exists. A rollback
that fails part-way can be run again, and it cancels a promotion that a crash interrupted. A
label-driven strategy accepts the restored model within a few seconds and judges it from then on.

## Choose the retraining strategy

`strategy` in `configs/retrain.yaml` holds the default (D-038). To try another one:

```bash
RETRAIN_STRATEGY=recovery docker compose up -d --wait orchestrator prefect-worker
```

The strategy starts from the present champion. A champion that was trained for `drift_signals` has no
error tables; `error_triggered` and `recovery` refuse it, and the orchestrator logs
`strategy_step_failed` with a hint. Register a first model for them with
`docker compose run --rm bootstrap python scripts/bootstrap.py --o-force-champion`.

## Reviews

People answer on the review screen at http://localhost:8002. They need an account:

| Task | Command |
|---|---|
| Add an account, or give one another role and password | `make account NAME=<name> ROLE=reviewer`, or `ROLE=viewer` |
| Who has an account | `make accounts` |
| Remove one; it is signed out at once | `make account-remove NAME=<name>` |

The first command asks for the password, which has at least 12 characters. A reviewer answers and writes
rules, a viewer only reads. A session ends after 12 hours. After five wrong passwords in a row a name is locked for 15
minutes; a new password lifts the lock.

Scripts use the API with the admin token:

| Task | Command |
|---|---|
| List open questions | `make reviews` |
| Answer one | `make review GROUP=<id> VERDICT=normal`, or `attack`, or `unsure`; add `QUESTION=<number>` when the list shows a later question than 1 |
| Everything about a group | `GET http://localhost:8002/groups/<id>` |
| Final decision of an event | `GET http://localhost:8002/decisions/<id>` |
| Follow all decisions | `GET http://localhost:8002/decisions?after=<next of the last answer>` |
| What serves, is tried, and is held; errors, drift, and open questions | `GET http://localhost:8002/status` |
| What the strategy did and why | `GET http://localhost:8002/actions?since_ms=0` |

The endpoints need `Authorization: Bearer $ADMIN_TOKEN` or a session. An event in the queue has no final
decision until its review is answered; the model's opinion is in `model_decision`. Every review has a
reason: `held part` when a segment hold sent it, `near the threshold` when the model passed it only
narrowly, `unusual combination` or `extreme values` when the unknown-attack detector is on and the event
does not look like normal traffic, and two that come from [rules](#rules).

An answer decides every event of the group that waits, and later ones until the group asks again. If it
is refused with `asked again`, look at the group once more: it has grown tenfold since the question that
was answered. To correct an answer, run `scripts/review.py <group> <verdict> --question <number>
--change`; both answers stay in the log. With `unsure` the model's decision stands.

A day has room for a limited number of questions, for all reasons together. On a source with groups
these are 50 when the day begins and one more per 1,000 events; `/status` shows how many were asked and
for how many there is room. On the others every event asks for itself, up to 5% of a day.

Groups are off by default, and only CICIDS2017 has them (D-060). `enabled` in `reviews.groups` of
`configs/data/<dataset>.yaml` switches them on or off; restart `consumer` and `reviews` after a change.
Before you switch them on, [test whether they suit the source](review-groups.md#groups-on-another-source).

## Rules

A reviewer can write a rule when they know something before the model does: an attack that it passes, or new
normal traffic on which it raises alarms. The page **Rules** of the review screen takes a rule through its
stages:

| Stage | What the rule does | What it takes |
|---|---|---|
| Draft | Nothing. It can run over the last days, 7 by default and 28 at most | A reviewer |
| Silent | It is checked on live traffic, and the model decides | A reviewer |
| Live | It decides 1%, 10%, 50%, or 100% of its hits | For up to 10% one reviewer, if it was silent for 3 days and at most 10% of at least 50 known hits were wrong. For everything else a second reviewer who asks for the same share |
| Ended | Nothing, and it does not come back | A reviewer at any time. By itself after 14 days, or when more than 20% of its last 200 hits with a label or an answer were wrong |

All of these days are days of event time. A smaller share and the end need one reviewer only. "Let it go on for
longer" gives a rule another 14 days from the newest event.

Before you switch a rule on, compare on its page:

- **Right and wrong hits.** They come from labels and answers. Hits without either are unknown, and the page
  shows how many there are. The numbers of past days flatter a rule, because whoever wrote it could see them.
- **Hits on which the model says the same.** The rule adds nothing there.
- **What it leaves.** Mistakes of the model of the same kind that the rule does not meet.

A rule that says "normal" can hide an attack until labels arrive. For 1% of the events that it decides, a person
is asked nevertheless; the reason in the queue is `sample of a rule`. When two live rules disagree about an event,
the reason is `rules disagree`.

**If a rule does harm, end it.** That counts from the next batch on. What it has decided stays decided, and this
lists it:

```bash
docker compose exec postgres psql -U driftguard -c "SELECT event_id, to_timestamp(event_time / 1000) FROM rule_hits WHERE rule = 1 AND decided ORDER BY event_time DESC LIMIT 20"
```

Scripts send the admin token, and `reviewer` with the name of the person who decides:

| Task | Request |
|---|---|
| Inputs that a rule can test, with their usual range | `GET http://localhost:8002/rules/options` |
| Run a rule over the last days | `POST http://localhost:8002/rules/past` with `{"conditions": [{"input": "dst_port", "test": "=", "value": 8080}], "decision": "attack", "days": 7}` |
| Keep it as a draft | `POST http://localhost:8002/rules` with the same and a `name`; `rule` with a number makes it a new version of that rule |
| Every rule, or one with what it has met | `GET http://localhost:8002/rules`, `GET http://localhost:8002/rules/<number>` |
| Change its stage | `POST http://localhost:8002/rules/<number>/versions/<version>` with `{"to": "silent"}`, `{"to": "live", "share": 0.1}`, `{"to": "renewed"}`, or `{"to": "ended"}` |

The limits are in `configs/rules.yaml`; restart `reviews`, `consumer`, and `orchestrator` after a change. With
`RETRAIN_STRATEGY=drift_signals` no rule ends because of its wrong hits, so look at them yourself.

## Reviews near the threshold

`review_budget` in the `policy` block of a source (`configs/data/<dataset>.yaml`) is the share of
normal events that may raise an alarm or wait for a review. Without it, or with `null`, no event goes to
review for its score.

- To switch these reviews off, change the setting and restart `serving`. This counts for the present
  champion as well.
- To switch them on, do the same. Only a model that stores the limit sends events, and one that was
  trained before has none. The next retraining brings such a model, a new first model at once:
  `docker compose run --rm bootstrap python scripts/bootstrap.py --o-force-champion`.

## Public demo

https://tirthborasaniya.github.io/driftguard/ shows the review screen with made-up data (D-061). The workflow
`demo` publishes it after a push to `main` that changes `web/`, once lint and tests have passed. The
repository needs this setting first: **Settings**, **Pages**, **Build and deployment**, Source: **GitHub
Actions**. Without it the job `publish` fails. The workflow can also be started by hand under **Actions**.

`make web-demo` builds the page and serves it on this machine. Its data is in `web/demo/data.ts`.

## Unknown-attack detector

It is switched off (DECISIONS D-046). To try it on a source, add the source to `sources` in
`configs/novelty.yaml` and restart `serving`. The label-driven strategies then train it with every model
and store it in the same version, so a promotion or a rollback changes both. A new first model brings
one at once:

```bash
docker compose restart serving
docker compose run --rm bootstrap python scripts/bootstrap.py --o-force-champion
```

To switch it off again, take the source out and restart `serving`. A detector that is stored with a
model then stays unused.

## Decision log

```bash
docker compose exec postgres psql -U driftguard -c "SELECT kind, reason FROM actions ORDER BY at_ms DESC, number DESC LIMIT 20"
docker compose exec postgres psql -U driftguard -c "SELECT stream, partition, to_timestamp(position_ms / 1000) FROM progress"
```

Scoring does not need Postgres. After an outage the writer continues with what waits in Kafka, up to
the size limit of the topics (3 GB of flows, 1.5 GB of predictions). The strategy stands still
meanwhile and then judges the missed days one after the other. The tables are created and migrated by
the services when they start.

## Pause or resume retraining

```bash
docker compose exec redis redis-cli set dg:retrain:paused:cicids2017 operator
docker compose exec redis redis-cli del dg:retrain:paused:cicids2017
```

A data-quality pause is set by the monitor and lifted by the next clean window; an operator pause
is never lifted automatically.

## Alerts

| Alert | Meaning | First action |
|---|---|---|
| `ConsumerLagHigh` | Lag above 50,000 for 2 min | Check serving latency; on Kubernetes check the ScaledObject |
| `DLQRateHigh` | More than 1% of events dead-lettered | Inspect `error_type` headers on `flows.dlq` |
| `ScoringUnavailable` | Batches dead-lettered after retries | Check `serving` health and the champion alias |
| `DecisionLogBehind` | Records cannot be stored or read, and no decision arrives | Check `postgres`, and look for `decision_log_unavailable`, `decision_refused`, or `decision_undecodable` in the log of `consumer`; the writer goes on by itself |
| `ReviewsWaiting` | Questions wait and nobody has answered one for a day | Answer them with `make reviews`, or accept that the hold learns nothing |
| `UnusualTraffic` | With the unknown-attack detector on: 20 times as many events as normal do not look like normal traffic | Read the newest ones with `make reviews`. If they show an attack, answer them; the labels then start a retraining. If they are a new kind of normal traffic, they stop being unusual once a model has learned from it |
| `NoCandidatePasses` | Three retrained models lost their trial within a week and none won | Read the trials in `/actions`; the traffic may have changed in a way that the features do not show. Decide whether the serving model may go on |
| `DriftDetected` | HIGH severity drift event | With labels, compare with the error rates in `/actions`; with `drift_signals`, watch the retraining run and the gate decision |
| `RetrainingFailed` | A run failed or could not be submitted | Read the Prefect run logs |
| `DataQualityFailed` | A window failed the GX suite, retraining paused | Inspect the failed expectations in the monitor log |
| `CanaryRolledBack` | A canary or champion was rolled back | Read the breaches in `promotions.jsonl` |
| `ScoringLatencyP95Breach`, `ScoringLatencyP99Breach` | Latency above the SLO | Check CPU and batch size |

## Replay dead letters

Messages on `flows.dlq` keep their original bytes and carry `error_type`, `error_msg`,
`source_topic`, and `source_offset`. Fix the cause, then re-produce the original value to the
source topic; idempotency keys prevent double scoring of events that were already scored.

## Percentile bounds and rejected runs

The percentile GX bounds are fitted once (`make fit-gx-bounds`) and only feed the reported
`gx_percentile_failure` signal; refitting them would hide drift. Training validation uses
physical bounds (DECISIONS D-022). A rejected retraining run (`rejected_data_quality`) means the
window holds null, infinite, or physically impossible values; do not loosen those limits.
`make report-gx-percentile` counts the real windows that fall outside the percentile bounds.

## Troubleshooting

- Compose asks for `POSTGRES_PASSWORD`: run `make env`.
- `password authentication failed` for `driftguard`: Postgres takes the password when its volume is
  created. Set the old value again, or change it with `ALTER USER` inside the container.
- The strategy judges no day: `GET /strategy` shows `newest_event_ms` and `day_ms`. A day is finished
  once predictions and labels have passed it in every partition, at the latest when the newest event is
  a day ahead.
- `serving` not ready: no champion is registered. Run `make bootstrap`.
- `MLFLOW_TRACKING_URI must be the http address`: an `.env` of the first version has a database file
  there. Remove the line, or set it to `http://localhost:5001`; `make env` names every such line.
- A command on the host cannot reach MLflow, or gets status 403: an older `.env` names port 5000, where
  AirPlay answers on a Mac. Change the line in the same way (DECISIONS D-055).
- `No such image: driftguard-app:dev`: run `docker compose build serving`. No other service builds the
  image (DECISIONS D-041).
- Monitor logs `percentile_bounds_missing` and reports no percentile signal:
  `configs/data/<dataset>_gx_bounds.json` is missing. Run `make fit-gx-bounds`.
- `PermissionError` writing `/app/results` or `/app/data`: the image was built for another uid.
  The image runs as `HOST_UID` and `HOST_GID` (`make` exports yours). On Linux, when calling
  `docker compose` directly, run `HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose up -d --build`.
  Never run compose as root, and never `chmod 777` the mounts (DECISIONS D-026).
- `rule_not_checked` in the log of `consumer`: the rule tests an input that events do not have, for example
  because stream features are switched off. The consumer skips this rule and checks the others.
- Stream features fail at startup: `IP_HASH_SALT` is empty.
- Prefect worker cannot deploy: check that `prefect-server` is healthy and `PREFECT_API_URL` is set.
