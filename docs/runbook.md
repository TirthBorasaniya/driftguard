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
| Kubernetes | `make k8s-up`, `make k8s-down` |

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

The first command asks for the password, which has at least 12 characters. A reviewer answers, a viewer
only reads. A session ends after 12 hours. After five wrong passwords in a row a name is locked for 15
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
does not look like normal traffic.

An answer decides every event of the group that waits, and later ones until the group asks again. If it
is refused with `asked again`, look at the group once more: it has grown tenfold since the question that
was answered. To correct an answer, run `scripts/review.py <group> <verdict> --question <number>
--change`; both answers stay in the log. With `unsure` the model's decision stands.

A day has room for a limited number of questions, for all reasons together. On a source with
`reviews.groups` in its config these are 50 when the day begins and one more per 1,000 events; `/status`
shows how many were asked and for how many there is room. On the others every event asks for itself, up
to 5% of a day. Without the `groups` block a source goes back to that; restart `consumer` and `reviews`
after a change.

## Reviews near the threshold

`review_budget` in the `policy` block of a source (`configs/data/<dataset>.yaml`) is the share of
normal events that may raise an alarm or wait for a review. Without it, or with `null`, no event goes to
review for its score.

- To switch these reviews off, change the setting and restart `serving`. This counts for the present
  champion as well.
- To switch them on, do the same. Only a model that stores the limit sends events, and one that was
  trained before has none. The next retraining brings such a model, a new first model at once:
  `docker compose run --rm bootstrap python scripts/bootstrap.py --o-force-champion`.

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
- Stream features fail at startup: `IP_HASH_SALT` is empty.
- Prefect worker cannot deploy: check that `prefect-server` is healthy and `PREFECT_API_URL` is set.
