# Demo

`make demo` plays twelve days and a morning on the running stack, in a few minutes. It needs a first
model that was trained on synthetic traffic, which `make bootstrap-synthetic` registers on a new stack.

1. For four days the traffic looks like the history, and the model is right about most of it. A few
   events a day go to review because their score is just below the threshold.
2. On day 0 new normal traffic arrives over UDP. Apart from the protocol it looks like the attacks, so
   the model raises an alarm on more than half of the normal traffic.
3. On the next day the hold suspects the new traffic without any label and sends the first events to
   review. The demo answers every question as a reviewer who is right about the newest event of a group.
4. As soon as labels confirm the false alarms, the strategy names the traffic type behind them and asks
   for a training run.
5. The candidate answers in shadow. When it wins its trial it serves, the hold ends, and the false
   alarms fall. A second round follows if the first model has seen too little of the new traffic. Until
   then much of that traffic scores just below the threshold, so the questions reach their limit, which
   is about 50 on days this small.
6. On the morning after the last day an attacker weakens an attack until the model passes it only just,
   and repeats it 1,200 times within 40 minutes, from another host each time. These events are one group.
   It asks four times, and nobody answers the last question.

```bash
make up && make demo
```

The burst waits on the review screen. Make an account and answer it there:

```bash
make account NAME=ana ROLE=reviewer
```

Then open http://localhost:8002. One answer decides all of these events, and the few questions behind it
are about ordinary traffic.

Every line that the demo prints comes from the review API: the share of false alarms, the answers and
what they decided, and the actions of the strategy with their reasons. The Grafana dashboard Model lifecycle
(http://localhost:3000) shows the same from the metrics.

## Playing it again

The model that serves at the end has learned the new traffic, so the demo asks for a new first model:

```bash
docker compose run --rm bootstrap python scripts/bootstrap.py --source synthetic --o-force-champion
```

The 28 days before the second run contain the new traffic already. It is no surge any more, and the hold
of step 3 starts on the same morning from the first labels instead.

## Drift signals

`make demo-drift` shows the strategy that needs no labels to start: a covariate shift in a stationary
slice of real CICIDS2017 traffic, drift events, a retraining, the PR-AUC gate on 3,000 labelled shadow
events, and a rollback. It restarts the orchestrator with `RETRAIN_STRATEGY=drift_signals`; run
`docker compose up -d orchestrator prefect-worker` afterwards to return to the default.
