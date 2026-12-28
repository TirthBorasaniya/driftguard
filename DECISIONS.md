# Design decisions

Each entry gives the context, the decision, the alternatives, and the consequences. The date is when
the decision was accepted or revised.

## D-001: Package layout `src/driftguard/` and removal of the flat layout
Status: accepted (2026-10-14)
Context: the first version used a flat `src/<module>` layout whose consumer embedded training, and its tests targeted Prefect 2 and Great Expectations 0.18 APIs that do not exist in the pinned environment.
Decision: one installable package, `src/driftguard/`, with separate subpackages for data, the producer and consumer, serving, monitoring, training, and orchestration. Threshold calibration, class weighting, and the ONNX export are ported from the flat layout.
Alternatives: restyle the old modules in place (rejected: the consumer's training path is the defect being removed, and the old tests cannot run against the pinned versions).
Consequences: the flat modules and their tests exist only in the git history.

## D-002: uv with exact pins and a lockfile
Status: accepted (2026-10-14)
Context: the first version pinned most direct dependencies but had no lockfile, so transitive versions could differ between installs.
Decision: `pyproject.toml` pins every runtime and dev dependency to an exact version and `uv.lock` records the resolution for Python 3.11.
Alternatives: pip with `requirements.txt` (rejected: no lock of transitive dependencies), Poetry (rejected: heavier for this use).
Consequences: upgrades happen in dedicated commits; Feast caps `redis` below 5.

## D-003: Idempotency with claim leases
Status: accepted (2026-10-14)
Context: a plain `SET NX` before scoring loses events if the consumer dies after claiming them but before producing predictions.
Decision: claim `dg:seen:{event_id}` as `pending:<owner>` with a lease longer than the worst-case batch (120 s, renewed between chunks), mark it `1` with a 48 h TTL after predictions are flushed and before the offset commit, and reclaim a pending key whose lease expired.
Alternatives: `SET NX` with the final TTL up front (rejected: loses events on a crash), Kafka transactions (rejected: ties scoring, Redis, and an HTTP call into one transaction that cannot be made atomic).
Consequences: after a crash, redelivered events wait up to one lease before they are reclaimed. Predictions that were flushed but not yet marked done are produced a second time. A done key is a durable duplicate marker for 48 h.

## D-004: Shadow scoring from the consumer
Status: accepted (2026-10-14)
Context: shadow results must be on the prediction record and must not add latency to the champion path.
Decision: in shadow mode the consumer sends each batch to `/score` and, concurrently, to `/score/shadow`; the champion latency is the response latency, and both scores go into one `predictions.v1` record. A shadow failure leaves `shadow_score` null and increments a metric.
Alternatives: the serving router calls the challenger itself and returns both (rejected: the response then includes challenger work unless it is made asynchronous with a side channel to Kafka).
Consequences: the consumer carries a small thread pool for shadow calls.

## D-005: Rollout controller in the orchestrator, aliases as the control plane
Status: accepted (2026-10-14)
Context: promotion and rollback must be reversible with one command and must not redeploy anything.
Decision: serving loads models by MLflow alias (`champion`, `challenger`, `previous_champion`) and swaps them atomically from a 10 s watcher; the orchestrator runs the shadow gate and canary guardrails and moves aliases; every move is appended to `results/promotions.jsonl`.
Alternatives: model files baked into images (rejected: promotion would be a rollout), a separate rollout service (rejected: another service with no extra guarantee).
Consequences: shadow pairs live in the controller's memory, so a restart during shadow restarts the collection.

## D-006: Partitioned parquet behind the Feast PushSource
Status: accepted (2026-10-14)
Context: an `ONLINE_AND_OFFLINE` push would write both Feast stores in one call. With Feast 0.49 the file offline store supports it only for a single-file batch source and rewrites that whole file on every push; a partitioned directory source fails.
Decision: push features online through a `PushSource`, and append the same rows to date-partitioned parquet that is the PushSource batch source. Training then reads the served values with point-in-time joins.
Alternatives: push to a single parquet file (rejected: O(file) rewrite per batch), a database offline store (rejected: another service).
Consequences: offline rows are written by the consumer rather than by Feast; a test records the Feast behavior. File names begin with the time of writing, so the rows of a date are read in the order in which they were stored. Training keeps the first label and the first features of an event that is stored twice, as the decision log does. Earlier versions gave random names, and chance decided which copy counted; such files are read first, in no particular order.

## D-007: Asynchronous retraining through a Prefect deployment
Status: accepted (2026-10-14)
Context: synchronous retraining inside the consumer reduced throughput from about 250 to about 64 msg/s.
Decision: the monitor publishes drift events; the orchestrator submits the `retrain/retrain-on-drift` deployment with `timeout=0` and a concurrency limit of 1 with collision strategy `CANCEL_NEW`.
Alternatives: a thread pool inside the consumer (rejected: shares CPU with inference), Celery (rejected: a second orchestration system).
Consequences: retraining no longer blocks ingestion; promotion becomes eventually consistent.

## D-008: Threshold selection
Status: accepted (2026-10-14)
Context: the decision threshold must reach `target_recall` on validation data. Many thresholds do, and the lowest of them flags every event.
Decision: scan thresholds from high to low and take the first at which recall reaches the target. It is the strictest threshold that meets the target, so it raises the fewest false alarms the recall floor allows.
Alternatives: the lowest threshold that meets the target (rejected: flags every event), a fixed 0.5 (rejected: ignores class imbalance).
Consequences: the threshold is chosen on a validation slice only and stored with each model version.

## D-009: Great Expectations bounds fitted once
Status: accepted (2026-10-14)
Context: bounds that are refitted whenever a window fails cannot detect anything.
Decision: `scripts/fit_gx_bounds.py` fits per-feature bounds at the 0.1 and 99.9 percentiles of the initial reference data once, writes them to `configs/data/<dataset>_gx_bounds.json`, and refuses to overwrite without `--o-force`; at least 99% of rows must lie within bounds.
Alternatives: refit on every window (rejected: hides drift), hard min and max (rejected: one outlier fails everything).
Consequences: CI uses synthetic bounds that are never committed. Since D-022 the bounds feed a reported signal only; training validation and the monitor's pause use physical limits.

## D-010: Monitor windows over two streams
Status: accepted (2026-10-14)
Context: flows and predictions arrive on different topics at different times.
Decision: count windows close when both streams have filled the same index range; Kyoto month windows close after 1,000 later events in both streams, and later arrivals for a closed month are counted as late.
Alternatives: join flows and predictions by event id (rejected: needs unbounded state for the join).
Consequences: a stalled stream stalls window closing.

## D-011: Per-event stream feature computation in event-time order
Status: accepted (2026-10-14), revised (2026-10-15)
Context: the first implementation computed unique counts, mean bytes, and SYN share once per source per poll batch, and pruned all window state by the newest event of the batch before any read. That had two defects: early events in a long batch got undercounts (even 0 for their own flow; 57% of 500-event batches in the CICIDS2017 stream span more than 15 s), and unique counts changed for 85 to 98% of rows when the poll size changed from 500 to 37.
Decision: process each batch in event-time order and, for each event, write its state and then read its features inside one pipeline; prune once per key after all reads. Counts use `ZCOUNT (t - w, t]`; unique counts, mean bytes, and SYN share use the up to six 10 s buckets ending at the event's own bucket.
Alternatives: batch-level reads (rejected: depends on Kafka poll boundaries and looks ahead, contradicting the determinism guarantee), a separate offline reimplementation (rejected: two implementations can disagree).
Consequences: about 18 Redis commands per event instead of a few per batch, a cost E3 measures with the features on and off. Features are identical for any batch split of an in-order stream.

## D-012: E1 behavioral-feature ablation by replay
Status: accepted (2026-10-14)
Context: the ablation needs behavioral features for every flow of the week.
Decision: replay the dataset through the same computer against Redis under a private key prefix, with the consumer's batch size, then delete that state.
Alternatives: a separate offline implementation (rejected: two implementations can disagree).
Consequences: E1 with the ablation needs Redis and the IP salt; replayed values equal served values for an in-order stream because features do not depend on batch boundaries (D-011).

## D-013: E2 runs offline
Status: accepted (2026-10-14)
Context: 20 seeds times every shift and magnitude is thousands of windows.
Decision: drive the production monitor core directly with shuffled base segments, one injected shift per run, and delayed labels at coverage 1.0 and 0.3; delay is measured in windows from the onset window.
Alternatives: run through Kafka (rejected: hours per cell with no change to the detector code under test).
Consequences: E2 measures detectors and policy, not transport.

## D-014: Redis, not Flink or Spark, for window state
Status: accepted (2026-10-14)
Context: per-key window state is small.
Decision: keep window state in Redis with TTLs of twice the window.
Alternatives: Flink or Spark Structured Streaming (rejected: a JVM stream processor adds an operationally heavy component without changing any guarantee this system makes).
Consequences: window correctness depends on the consumer's batch ordering and on Redis TTLs.

## D-015: Initial champion without the gate
Status: accepted (2026-10-14)
Context: the gate compares a challenger with an incumbent, and a fresh stack has none.
Decision: `scripts/bootstrap.py` trains the initial champion on the initial training period (Monday and Tuesday for CICIDS2017, because Monday has no attacks; 2006 and 2007 for Kyoto), registers it as `champion`, and logs it as `bootstrap` in `promotions.jsonl`.
Alternatives: serve a dummy model until the first retraining (rejected: scores would be meaningless).
Consequences: this is the only model that serves without passing the gate; it is stated as a limitation.

## D-016: E1 validation by held-out blocks
Status: accepted (2026-10-15)
Context: a random slice of the training days puts a temporal neighbor of every fit row into validation: a stratified 10% slice gave a validation PR-AUC of about 1.0 and thresholds near 0.99999. A newest-slice validation, as retraining uses, does not work here because the last 60,000 training rows hold 7 attacks.
Decision: hold out whole contiguous blocks of the stream (every 10th block of 5,000 flows) for threshold selection. Test days stay untouched.
Alternatives: random slice (rejected: leaks neighbors), newest slice (rejected: almost no attacks).
Consequences: blocked validation did not change the threshold (0.999998) or the validation PR-AUC (1.0), so leakage was not the cause of the extreme threshold; D-019 covers the cause. Validation contains only attack families seen in training, so recall on unseen families at the stored threshold can be low; E1 reports it per family.

## D-017: Load-test switch for stream features
Status: accepted (2026-10-14)
Context: E3 must report the throughput cost of stream features.
Decision: `STREAM_FEATURES_MODE=off`, read by the consumer, replaces the behavioral features with zeros so the request shape and the model input are unchanged while the Redis window work disappears. It is documented as load-test only.
Alternatives: a second model without the features (rejected: changes the scoring cost being compared).
Consequences: results produced with the switch off are keyed `stream_features=off` in the E3 file.

## D-018: Kubernetes validation without a cluster
Status: accepted (2026-10-15)
Context: a kind cluster is too heavy to start on every push.
Decision: CI validates the chart with `helm lint`, `helm template`, and kubeconform, using CRD schemas for Strimzi, KEDA, and the Prometheus Operator. A separate workflow runs a reduced E3b on kind with synthetic data (D-025).
Alternatives: no manifest validation outside a cluster (rejected: errors would surface only at install time).
Consequences: kubeconform downloads CRD schemas at CI time.

## D-019: Model capacity chosen so the threshold keeps headroom below 1.0
Status: accepted (2026-10-15)
Context: with 400 trees, seen attackers score within about 3e-6 of 1.0, so the threshold that reaches recall 0.95 sits in a saturated tail. A seen family (SSH-Patator) with a median of 5e-6 below 1.0 fell just past it and had recall 0.000, while a 100-tree model recovered it. The stored threshold was brittle to score shifts far smaller than any real drift. The analysis used E1 output with per-family recall on the test days, so the choice is not independent of the test data.
Decision: choose `n_estimators` by a rule evaluated on validation only: the largest of {50, 100, 150, 200, 300, 400} (learning rate 0.05) whose blocked-validation threshold has at least 1e-3 of headroom below 1.0. That is 100 (headroom 5.5e-3; 150 trees gives 4.9e-4). Training also records `threshold_headroom` and logs a warning below 1e-3.
Alternatives: keep 400 trees and report the brittle operating point (rejected: the per-family recall would reflect float saturation, not the model), calibrate scores after training (rejected: a monotone mapping keeps the ranking, so the same attacks fall below the threshold), choose the count from test-day recall (rejected: tuning on the evaluation).
Consequences: validation ranking is unchanged (PR-AUC about 1.0). `docs/results.md` names the use of test-day output next to E1.

## D-020: KSWIN on a subsampled score stream (policy version 4)
Status: accepted (2026-10-15)
Context: a reduced E2 run (2 seeds, 24 windows) showed `kswin_score` flagging 68 to 92 of every 100 stationary windows and the combined policy raising 15 to 26 false alarms per 100 windows, about one spurious retraining trigger every four to five windows. KSWIN runs a KS test per update, so a 5,000-event window holds thousands of overlapping tests at alpha 0.005; on stationary continuous scores it fired about 4 times per 5,000 events in 40 of 40 windows. A limit on detections per window cannot fix this: KSWIN resets after each detection, and its count under a persistent strong shift (about 6 per 5,000 events) was close to its count without one (about 4).
Decision: keep alpha 0.005, window 500, and statistic size 100, and feed KSWIN one score in `stride` events, with stride 100 (`kswin.stride`), so a window holds about 50 tests. The policy version is 4 because the semantics of `kswin_score` changed. Measured on beta-distributed scores: 4.8% of stationary windows flagged, a strong shift detected in the first window in 8 of 8 runs, a mild shift within two windows in 6 of 8.
Alternatives: a calibrated detection-count limit (rejected: no power, see above), feeding window means (rejected: needs hundreds of windows of history), dropping KSWIN (rejected: it is the only label-free test that compares recent scores with the scores just before them; score PSI compares with the training reference).
Consequences: KSWIN needs about 50,000 events before its first test, because its 500-score window spans that many. E2 reports the resulting rates.

## D-021: E2 applies the same GX suite as the deployed monitor
Status: accepted (2026-10-15), see D-022 for the suite
Context: the deployed monitor blocks any window that fails its Great Expectations suite and pauses retraining, but E2 originally ran the policy with no suite, so its combined-policy delay and miss rate described a system that does not exist.
Decision: E2 builds the monitor's validator for each dataset (D-022) and runs the policy with it. Each shift reports the clean-window failure rate (failures per 100 windows before onset) and the share of windows blocked after onset next to the policy rows.
Alternatives: leave E2 without GX (rejected: misreports the system).
Consequences: E2 takes longer (about 0.5 s per window for the suite).

## D-022: Validation suites check data quality, not distribution
Status: accepted (2026-11-03)
Context: one validator with bounds fitted at the 0.1 and 99.9 percentiles of the reference (1% of values may lie outside) served both the monitor and the training flow. In a reduced E2 run it blocked every window after the onset of every covariate shift on both datasets, even at factor 1.2, so the combined policy detected none of them although PSI alone caught each within one window. On real CICIDS2017, with bounds fitted on Monday and Tuesday, the newest 60,000 flows of Wednesday pass, but windows from Thursday and Friday, the days with new attack families, fail (2 to 10 of 83 features outside tolerance), and retraining on them ended as `rejected_data_quality`. Percentile bounds cannot tell broken data from drifted data.
Decision: the monitor and the training flow check data quality only: every feature finite, non-null, and within the physical limits in the dataset config (ports up to 65535, non-negative durations and counts), with a minimum row count. The monitor tolerates no violation (`gx.monitor_mostly: 1.0`); training validates with `gx.training_bounds: physical_bounds`. The percentile bounds are never refitted. They feed a second suite in the monitor that only reports (`gx_percentile_failure`, `gx_percentile_failed_features`, and the counter `driftguard_gx_percentile_failures_total`) and never enters the policy or pauses retraining. `scripts/report_gx_percentile_windows.py` counts the real windows outside them and writes `results/gx_percentile_windows.json`.
Alternatives: loosen `gx.mostly` until real drift passes (rejected: arbitrary, and it weakens the check), keep percentile bounds for training only (rejected: it refuses the drifted windows that retraining exists for).
Consequences: on real windows 0 of 80 failed (both datasets), and windows with a negative, null, or infinite value fail. Drifted windows reach retraining, so E4 exercises the promotion gate on them. Invalid data (null, infinite, negative durations, ports above 65535) still ends a run as `rejected_data_quality`.

## D-023: Change-point detections are latched for the debounce span (policy version 5)
Status: accepted (2026-11-03)
Context: ADWIN and KSWIN are change-point detectors. Each fires once at the change and then adapts to the new level, so a persistent shift produces one flagged window, not a run of them. The policy requires `debounce_windows` (2) consecutive flagged windows, so a shift visible only to a change-point detector could never be emitted. A reduced E2 run showed this: the CICIDS2017 prior shift to 10% attack rate was detected only by ADWIN and 0 of 2 shifts produced a drift event.
Decision: a detection by `adwin_error` or `kswin_score` keeps its signal flagged for `debounce_windows` windows, counting the window in which it fired. Two consecutive flagged windows therefore follow from a single detection, and the debounce rule is unchanged for threshold signals (`psi_max`, `psi_share`, `drift_share`, `score_psi`). Latches are cleared when an event is emitted and when a model is promoted, and they expire on schedule through a window that fails the GX suite (data quality never extends a latch). Severity is computed from the latched state, so a latched ADWIN detection still yields HIGH. The policy version is 5 because the semantics of a flag changed.
Alternatives: leave the debounce rule unchanged (rejected: ADWIN alone could never trigger retraining, and it is the only signal that sees label-conditional change), lower `debounce_windows` to 1 (rejected: weakens debounce for the noisier threshold signals), latch for a longer span (rejected: lengthens the effect of a false detection without detecting anything sooner).
Consequences: a single ADWIN or KSWIN detection can now emit an event once `min_labeled` and the cooldown allow it, so those detectors' false-alarm rates enter the combined policy directly. They are statistically controlled (ADWIN delta 0.002, KSWIN alpha 0.005 with the stride of D-020), and E2 reports the combined false alarms per 100 no-drift windows under policy 5.

## D-024: The Strimzi operator runs in its own namespace and every kind install is idempotent
Status: accepted (2026-11-06)
Context: the k8s-nightly job failed at the Strimzi install with "rolebindings strimzi-cluster-operator, strimzi-cluster-operator-watched, and strimzi-cluster-operator-entity-operator-delegation already exist". `k8s_up.sh` installed the operator into `driftguard` with `watchNamespaces={driftguard}`. The chart (0.45.0) creates RoleBindings in its release namespace and again in every watched namespace, so naming the release namespace as watched renders those three twice. Rendering the pinned chart with `helm template` reproduced exactly those three duplicates.
Decision: the operator is installed into a dedicated `strimzi` namespace and watches only `driftguard`. The rendered chart then has no duplicate resource. All five releases use `helm upgrade --install`, and namespaces are created with `kubectl create namespace --dry-run=client -o yaml | kubectl apply -f -`, so a re-run converges. `make k8s-validate` renders the Strimzi chart with the namespaces and version taken from `k8s_up.sh` and fails on any duplicate (kind, namespace, name), which `helm template` and kubeconform do not report.
Alternatives: drop `watchNamespaces` so the operator watches its own namespace (rejected: couples the operator to the application namespace and hides the same mistake if a watch list is added later), keep one namespace and remove the duplicate RoleBindings by hand (rejected: a patched release drifts from the chart).
Consequences: the operator pods run in `strimzi`, the Kafka cluster and its bootstrap service stay in `driftguard`, so the KEDA trigger and the application settings are unchanged. The workflow triggers are unchanged.

## D-025: Stack workflows run on manual dispatch only until one manual run passes
Status: accepted (2026-11-06)
Context: `k8s-nightly.yml` failed at its first run (D-024), and neither it nor `integration.yml` has completed a run. A scheduled workflow that fails every night hides new failures.
Decision: both workflows keep only the `workflow_dispatch` trigger. Their nightly schedules return after a manual run of each passes.
Alternatives: keep the schedules (rejected: every run fails until the first manual pass), delete the workflows (rejected: they are the only automated check of the full Compose and kind stacks).
Consequences: no automatic nightly signal for the Compose and kind stacks until the schedules are restored.

## D-026: The application image runs as the host uid and gid
Status: accepted (2026-11-06)
Context: the first integration.yml run failed in bootstrap with `PermissionError: [Errno 13] Permission denied: '/app/results/promotions.jsonl'`. The image created its service user with the fixed uid 10001, while `./results` is a bind mount owned by the user that runs Compose. Docker Desktop on macOS maps ownership so the mismatch is invisible there; on a Linux runner (uid 1001) the container user cannot write the directory.
Decision: `app.Dockerfile` takes `APP_UID` and `APP_GID` build arguments (default 10001) and creates the service user with them, refusing 0. `docker-compose.yml` passes `HOST_UID` and `HOST_GID`, the Makefile exports the current user's ids, and the workflow exports the runner's before it builds. The workflow and `make up` create `data/raw`, `data/processed`, and `results` first, because Docker creates a missing bind-mount source owned by root. No directory is made world-writable.
Alternatives: set `user: HOST_UID:HOST_GID` at run time (rejected: the `app_data` named volume copies its ownership from the image, uid 10001, so a process running as another uid still cannot write it), a named volume for results in CI (rejected: it hides the mismatch in CI only, and developers read `results/` on the host), `chmod 777` on the mount (rejected: widens permissions).
Consequences: the image is built per user; the default stays 10001, which the Kubernetes chart (`runAsUser: 10001`, `fsGroup: 10001`) and `docker build` in `k8s_up.sh` keep using. The base image can have a group with the host's gid under another name: 20 is `dialout` there and the group of every macOS user. No group is created then, so ownership is set by number and never by the name of the group. Two warnings from the same run are fixed with it: the ONNX export declared the `label` output with a fixed shape of 1, so ONNX Runtime warned on every batch of another size (the output now has a dynamic `batch` axis), and GitPython warned at startup because the image has no git binary (`GIT_PYTHON_REFRESH=quiet` in the image environment).

## D-027: An alias move is stored before it is applied
Status: accepted (2026-12-24)
Context: `promote` changed three aliases, the rollout mode, and the log in five separate writes. A crash after the champion alias had moved left the challenger alias and the `canary` mode in place, so the restarted controller promoted a second time and overwrote `previous_champion` with the new model. Rollback then restored the model it was meant to remove. A crash inside `decline` left an active mode with no challenger, and every later drift event ended as `skipped_active_rollout`. A retraining run that failed to start shadow left a challenger alias, and every later run ended as `skipped_active_challenger`. Unit tests reproduce all three.
Decision: the controller writes the complete move to `dg:rollout:{dataset}:pending` in Redis before the first alias changes, and its next step finishes a move it finds there. Every write in a move can be repeated, and the mode change that ends the stage deletes the stored move in the same transaction. Rollback writes the mode first, which cancels an interrupted promotion, and clears `previous_champion` last, so that it can be repeated. A challenger alias blocks retraining only while a shadow or canary stage is active.
Alternatives: infer an interrupted promotion from the aliases (rejected: a half-finished rollback can leave the same pattern), only reorder the writes (rejected: a crash after the first write still loses the older rollback target), a workflow engine (rejected: another service for five writes).
Consequences: after a crash the log can hold the same move twice, the second entry marked `resumed`. A rollback and a promotion that run at the same moment in different processes are still not serialized. The recovery is covered by unit tests only; it has not been exercised on the live stack.

## D-028: Segments explain a change in the error rate
Status: accepted (2026-12-24)
Context: the drift signals say that the input changed, not whether the change matters or what to do about it. In the Kyoto stream most months look different from the training data and the model still ranks well, and the same mix of all traffic can hide a complete change of the normal traffic when the attack share moves at the same time.
Decision: each source lists `segments` in its dataset config: columns, optionally with listed values or ranges, whose combinations name groups of events (`tcp/smtp`). Normal events and attacks are counted separately. A change of the false-alarm rate or the miss rate is split exactly, per segment, into a part from a changed share and a part from a changed error rate, and the policy stores the split with every action.
Alternatives: a classifier that tells old from new events (rejected: it separates healthy months from the training period as easily as broken ones), one drift score per feature (kept as a signal, rejected as a diagnosis: it does not say whether errors changed), attributions such as SHAP per event (rejected: they explain a score, not the change of an error rate, and cost far more).
Consequences: the code does not know what a segment means, so a new source needs only config. A cause that does not follow the chosen columns shows up as a changed error rate within segments.

## D-029: The recovery policy waits, resets the threshold, or retrains on labelled evidence
Status: accepted (2026-12-24)
Context: the drift policy retrains on any flagged window. Many excursions end by themselves within days, and a model whose scores moved but still separates the classes needs a new threshold, not new training.
Decision: `RecoveryController` judges the serving model on windows with at least 200 labelled events per class. An excursion starts when the 95% interval of the false-alarm or miss rate lies past its limit and ends when the rate itself is back inside. The policy waits `confirm_days`, then resets the threshold if recent labels show that recall holds at the new one, and otherwise retrains and starts a trial (D-030). A good ROC-AUC does not justify a reset, because recall at a 1% false-alarm budget can fall while ROC-AUC stays high. The replaced model stays available for `probation_days` and returns if it wins. Every wait has a maximum (`wait.max_days`); after it, or after two refused models in one excursion, a person is asked and automatic retraining pauses. The serving model stays in place meanwhile.
Alternatives: retrain on a schedule or as soon as a limit is crossed (both kept as arms of E6), start and end an excursion at the same bound (rejected: a rate near the limit then starts and ends one every few days and never leads to an action), reset the threshold on ROC-AUC alone (rejected, see above).
Consequences: the policy needs labels; without them it asks a person after `wait.max_days`. The intervals treat events as independent, although one attack campaign produces many similar events, so they are too narrow; this is why an excursion must also last `confirm_days`. In E6 the policy keeps up with monthly retraining at less than half of its model changes, but error-triggered retraining, which has no wait and no threshold reset, ranks better and catches more attacks. It is therefore an option and not the default (D-038).

## D-030: Trials compare ROC-AUC and recall at the budget
Status: accepted (2026-12-24)
Context: the shadow gate compares PR-AUC on the first 3,000 shadow events. PR-AUC depends on the attack share, which moves from under 10% to almost 100% between months of the Kyoto stream. When nearly every event is an attack, any model scores close to 1 and a much better challenger is refused.
Decision: a candidate wins when it gains on ROC-AUC or on recall at the false-alarm budget and loses on neither, by the paired bootstrap interval, resampled within each class. Both measures ignore the attack share. Only events after the training count. A trial looks at them at 200 and at 1,000 events per class, or at its deadline, with 97.5% intervals, which keeps the chance of a false difference over two looks at 5% per measure. PR-AUC is stored next to the attack share and not used.
Alternatives: a single look at 200 events (rejected: it cannot see small gains), a single look at 1,000 (rejected: it delays the recovery from a clear break by days), a look every day without correction (rejected: it promotes equal models too often).
Consequences: a trial on few campaigns can still pick the wrong model, for the same reason as in D-029; the probation after a promotion limits the damage. A ranking does not judge the threshold that will be served. In August 2014 the busiest day of a new kind of normal traffic was held out to set the threshold; the promoted model had not learned from it, and its threshold missed most attacks until the next retraining. D-036 and D-037 remove both causes.

## D-031: One stored decision per event
Status: accepted (2026-12-24)
Context: idempotency claims stop almost every repeat, but a consumer that dies after publishing a batch and before marking it done scores that batch again (D-003). A monitor that reads the topic counts those events twice.
Decision: a decision log with a unique key on `event_id` keeps the first decision and its first label and only counts repeats. The monitor, the policy, and the gate read the log. `SqlDecisionLog` works on SQLite and Postgres and is migrated with Alembic; `ReplayLog` keeps the same data in arrays, because a replay of nine million events does not need a database. Both pass the same contract tests. A test kills the batch processor between publishing and marking a batch done and requires one decision per event.
Alternatives: Kafka transactions (rejected: they cover the topics, not Redis or a store outside Kafka), deduplicate in every reader (rejected: three readers would repeat it).
Consequences: SQLAlchemy and Alembic, already installed through MLflow and Prefect, are now declared. D-039 describes how the live stack fills and reads the log.

## D-032: The recovery policy is evaluated by a replay under a fixed protocol
Status: accepted (2026-12-24)
Context: the monthly attack shares and breaks of the whole Kyoto stream were known before the policy was written, so a result on it can flatter the design. Comparing with a weak baseline would do the same.
Decision: `docs/evaluation-protocol.md` fixes settings, metrics, margins, and success criteria before the final run. The recipe is tuned for monthly retraining and the policy settings on 2008 to 2010; that stage never loads later events. The final stage refuses to start unless the tuning result and the chosen settings are committed. The report years are described as seen, and every setting of the grid is reported on them. An arm that retrains as soon as a limit is crossed follows all other rules of the policy, which separates the effect of the wait and the threshold reset from that of retraining on labelled errors. Labels arrive late in the replay, and a test replaces everything after a cut-off and requires identical decisions before it.
Alternatives: a random split (rejected: it mixes months and hides drift), tuning on all years (rejected: no years left to report), running every arm on the live stack (rejected: seven arms and five seeds of nine million events would take days).
Consequences: the offline result does not cover serving latency, the canary stage, or failures of services.

## D-033: A segment hold reviews the part of the traffic that the explanation blames
Status: accepted (2026-12-24)
Context: a confirmed error rate needs labels, and a retrained model needs a trial, so the policy acts one to three weeks after a break. The explanation by segment is known much earlier, but no action depended on it.
Decision: `SegmentHold` sends one part of the traffic (a segment within a score band) to review and leaves the rest to the model. Without labels, a part is suspected when its share and its number of events are several times the highest day seen before the model served and one segment accounts for most of the surge. That alone is weak evidence, because most surges are attack waves that the model handles, so 50 events are reviewed first and the verdicts decide. With labels, a part is held when it contains most of the wrong decisions and is wrong too often. When no segment stands out, nothing happens. Verdicts release the part once at most 20% of the decisions there are wrong, and a new model or threshold ends every hold. At most 5% of the events so far on a day go to review. The hold never changes the model, the threshold, or the time of a retraining, so its effect can be measured alone.
Alternatives: act on the total shift of the traffic (rejected: on the tuning years it nearly always blames one of the two largest segments, where the model is fine), hold a whole segment (rejected: alarms and passed events of one segment differ in how reliable they are), compare only shares (rejected: when one segment falls silent, the shares of all others rise), let the model wait for review without a cap (rejected: a large segment would flood the reviewers).
Consequences: without labels, a change inside a large segment is not seen; attacks that start to look like the normal traffic of such a segment are found only when labels arrive. The main result assumes reviewers who are right and answer by the next day; E7 repeats it with reviewers who are wrong 10% of the time, need 3 days, or both, and for other prices of a wrong decision. The setting that decides when a surge counts hardly changes the benefit but strongly changes how often a cause is named on quiet days, so the quietest of the equally good settings is used. The way to start a hold without labels stays, because it is the only one that reacts within a day and before any label, and on injected breaks it names new traffic almost always. On the real traffic of 2011 to 2015 it added almost nothing: with the first seed 7 of 43 holds started that way, and they account for 1.2% of the reviews and 1.1% of the wrong decisions found. On the injected breaks of E8 they account for 25% of the reviews and 35% of the wrong decisions found.

## D-034: Breaks are injected into shuffled real days
Status: accepted (2026-12-24)
Context: the Kyoto stream has a handful of real breaks, and nobody knows their exact cause. Naming the right cause needs breaks whose cause is known.
Decision: E7 takes real days of the tuning years in random order and removes, adds, or shifts one segment at a random moment. Shuffling keeps the variation between days and removes any trend, so the injected change is the only lasting one. Events of a new or shifted segment are real events moved to that segment, not invented feature values. Scenarios for tuning and for testing are different draws, and about a fifth of them have no break. As a baseline, the same number of reviews is spent evenly on the events nearest to the threshold.
Alternatives: inject into the days in their real order (rejected: a real change nearby would count as a false alarm), multiply features by a factor as in E2 (rejected: values that never occur are easy to notice), draw days with replacement (rejected: a retrained model would meet events again that it was trained on).
Consequences: the scenarios are harder than a clean simulation, because some days have almost no mail or many attacks, and easier than reality, because only one thing changes at a time.

## D-035: The policy setting is chosen for speed at equal quality
Status: accepted (2026-12-24)
Context: the first rule took the setting with the fewest model changes among those of equal quality on 2008 to 2010. These years have no large break, so the rule rewarded a policy that does nothing: it chose to accept a recall loss of 0.20 and to wait seven days, and in trial runs that policy often did not act at all when attacks started to look like normal traffic.
Decision: a setting has to meet both success criteria on 2008 to 2010 (quality, and at most half of the model changes of monthly retraining). On injected breaks it may not act more often on quiet days than the earlier choice. Of the settings that remain, the one with the shortest mean time to a useful action on harmful breaks is taken; a break without one counts with all 30 days. When every setting of equal quality acts more often on quiet days than the earlier choice, the quietest of them is taken and this is reported. The scenarios used for this are never used for the test.
Alternatives: keep the rule and only narrow the grid (rejected: it would still take the slowest setting that is left), weigh speed against quiet days with a price (rejected: another number to justify), choose by speed alone (rejected: a setting that confirms after three days acts several times as often on quiet days).
Consequences: the choice depends on the kinds and sizes of the injected breaks. No setting of equal quality was as quiet as the earlier choice, so the quietest of them is in use; it resets the threshold or retrains between two and three times as often on quiet days. `results/e6_tuning.json` lists every setting, and E7 reports the earlier and the new choice side by side.

## D-036: One hour in five sets the threshold, not one day in five
Status: accepted (2026-12-25)
Context: a model learned from four of five days and the fifth one set its threshold and its reference recall. When a new kind of normal traffic appeared in August 2014, its busiest day was a held-out one. The model scored that day as attacks, the threshold rose above these scores, and most real attacks fell below it. Whether this happens depends only on which day the split holds out, so every strategy is exposed to it.
Decision: hold out one block of time in five, and make a block one hour. Every day, also the newest, is then on both sides, while events that follow each other mostly stay together. The block length is a setting, because a source with two days of history needs shorter blocks for its first model.
Alternatives: train a second time on all rows and keep the threshold of the first model (rejected: the threshold belongs to the scores of the other model), always train on the newest days and set the threshold on older ones (rejected: the threshold then ignores the traffic that matters most), set the threshold on single random events (rejected: neighbouring events are nearly equal, so the held-out ones would not be new to the model).
Consequences: the held-out hours are closer to the training rows than whole days were, so the threshold can be slightly too low. On 2008 to 2010 the false alarms of the following month hardly changed. On 2011 to 2015 monthly retraining alarms on 4.9% of the normal events instead of 4.5% and catches 93.9% of the attacks instead of 93.1% (diagnostic of E8 against E6). E6 and E7 were run with whole days; E8 and its diagnostic use hours.

## D-037: A trial also compares the decisions at the thresholds that serve
Status: accepted (2026-12-25)
Context: a trial compared ROC-AUC and recall at a threshold set on the events of the trial (D-030). It never looked at the threshold stored with the candidate. A candidate could rank better and still miss most attacks at its own threshold, and a serving model whose only fault was a drifted threshold could not be replaced, because no candidate ranks better than it.
Decision: the trial compares a third thing, the wrong decisions of both models at the thresholds they serve with, by the same paired bootstrap. They are weighed twice: per event, in the mix of the labelled traffic, and per class, as the mean of both error rates. A candidate loses if it is clearly worse in either way, also when it ranks better. It wins if it is clearly better in one of them and loses on nothing else.
Alternatives: count wrong decisions per event only (rejected: when attacks are rare, a model that misses nearly all of them makes few wrong decisions), per class only (rejected: against a model that alarms on everything, one that misses two thirds of the attacks looks better), test the candidate against the limits that start a retraining (rejected: after a change of the traffic no model may meet them, and the worst one would stay for good), set a new threshold from the events of the trial (rejected: a few hundred events at a 1% budget give a noisy threshold, and in August 2014 a strict budget on the new traffic would have missed far more attacks than it saved false alarms). On the tuning scenarios all rules that look at the decisions did about equally well, so the choice follows the cases in which the others fail.
Consequences: error-triggered retraining can now repair a drifted threshold by itself. A trial can end with a refusal although the serving model is bad, if the candidate is worse; the strategy then retrains on the next labelled window, and an alert reports several refusals in a row. On the unused breaks of E8 the default makes 2.5 fewer wrong decisions per 1,000 events than with the recipe and the trial before D-036 and this change (interval 0.7 to 4.3), because it misses fewer attacks. More candidates win: on 2011 to 2015 the default trains 116 times and changes the model 75 times, instead of 101 and 63 times in E6.

## D-038: Retraining on labelled errors with a segment hold is the default
Status: accepted (2026-12-25)
Context: E6 compared eight ways to maintain a model on 2011 to 2015. The recovery policy met its criteria against monthly retraining but lost to error-triggered retraining, and it made more wrong decisions in the 30 days after both breaks: 7,656 against 3,057 from June 2013, and 24,550 against 12,609 from 5 August 2014. The segment hold avoided more wrong decisions than the same number of reviews nearest the threshold.
Decision: `strategy: error_triggered` in `configs/retrain.yaml`, with the segment hold beside it. The strategy retrains as soon as a labelled window is past a limit, and it stores the segments that explain the change with every retraining. The recovery policy stays available as `recovery` for sources where a training run or a label is expensive: in E6 it needed 28 instead of 63 model changes, 38 instead of 101 trainings, and 4.7 instead of 6.9 million labels, and it raised fewer false alarms (3.4% instead of 4.3% of the normal events). It caught fewer attacks (92.3% instead of 93.4%). `drift_signals` keeps the earlier behaviour for deployments without a decision log.
Alternatives: make the recovery policy faster (rejected for now: its remaining advantage is that it waits), choose the strategy per source by its costs (left to the operator: the costs of a label and of a training run are not known to the code), drop the recovery policy (rejected: it is the only strategy that asks a person when evidence is missing).
Consequences: the choice was made on years that had been seen, after looking at the results, so E6 is not evidence for the default. E8 tested it on 360 injected breaks that no earlier run had used. Without the hold it makes 3.0 fewer wrong decisions per 1,000 events than the recovery policy (interval 1.1 to 4.9). With the hold beside both, the difference of 1.7 is not clear (3.3 fewer to 0.03 more), and the recovery policy needs 41% fewer trainings, 36% fewer model changes, and 9% fewer labels. The default stays, because it is not clearly worse on any kind of break and, in the diagnostic replay of 2011 to 2015, makes fewer wrong decisions in the 30 days after both real breaks (2,403 instead of 5,233, and 14,339 instead of 19,627, both with the hold). The recovery policy with the hold is the alternative where trainings or labels are expensive. Wikipedia edits are the untouched test. The default never asks a person; an alert does when no candidate passes.

## D-039: The live stack runs the evaluated strategy on a log that Kafka fills
Status: accepted (2026-12-25)
Context: a second implementation of the strategy for the live services would make the offline results say little about them. The live services also crash, and a strategy that forgets a trial or repeats a promotion is worse than none.
Decision: the orchestrator runs the same strategy, trial, and hold classes as the replay. Only what surrounds them differs: labelled decisions come from Postgres, candidates from the training flow, and the candidate's scores from the shadow stage. The strategy works in event time and judges one finished day at a time; a day is finished once every partition of the predictions and of the labels has passed it, or the newest event is a day ahead. Each step saves the complete state, its actions with their evidence, and the used verdicts in one transaction. Only then are the aliases, the rollout mode, and the held parts brought in line with that state, and the same happens at every start. A training run has the id of its day, so a repeated step finds the run that exists. It is asked for only when the offline store has the labels that the log has, because different consumers fill the two and the newest traffic must be in the window. A champion that somebody else has set, for example with `make rollback`, is accepted. What the replaced model decided on the day of the change is left out, for the error rates and for the hold: its score bands say nothing about what is normal for the new one, and a day that another model scored would look like a surge.
The scoring consumer writes nothing to Postgres. A separate thread copies predictions and labels from Kafka into the log and commits its offsets after the transaction, so scoring goes on while the database is down. A record that the database refuses is counted and left out, because it would otherwise stop the log for good. Both predictions of an event that was scored twice have the same key and arrive in order, and the first one stays.
Alternatives: write the decision before publishing it (rejected: an outage of the database would stop scoring), store only the actions and replay them after a restart (rejected: labels that arrive late would change the replay), a canary stage after the trial as with `drift_signals` (rejected: a candidate has answered every event in shadow through the same router, a canary of 20,000 events would take weeks on the Kyoto traffic, and E6 to E8 measure a promotion right after the trial).
Consequences: a unit test runs the real services in one process and requires the decisions, actions, holds, and reviews of the replay, event for event. Another one kills the strategy and the writer before and after each of their effects and requires the same outcome. Postgres is a new service and its password a new secret. The Kubernetes chart has no Postgres and stays on `drift_signals`. The history of the first model is stored in the offline store at bootstrap, because later training windows reach back to it.

## D-040: Held traffic is marked while it is scored and waits in a review queue
Status: accepted (2026-12-25)
Context: a hold is useful only if the receiver of a decision knows that a person will make it.
Decision: the strategy publishes the held parts in Redis, and the scoring consumer marks an event of a held part with `review` in its prediction, within the daily cap. The counters of a day are in Redis too, so a restarted or a second consumer keeps the cap. The decision writer puts a marked event into the queue in the same transaction as its decision. A small API lists the queue, takes one verdict per event, and reports the final decision of an event: the model's, a reviewer's, or none yet. The verdicts are evidence for the hold on the next day. All endpoints need the admin token.
Alternatives: let the writer choose the events for review (rejected: the published prediction would not say that the event is held), a topic for reviews (rejected: the queue needs one answer per event, which a table with a key gives), endpoints on the serving router (rejected: the scoring service would depend on the database).
Consequences: two consumers that route at the same moment, or a batch that is scored twice after a crash, can exceed the cap by one batch. Reviewers share one token, so the name they give is not verified. Verdicts are not used as labels for training.

## D-041: One service builds the image that all of them run
Status: accepted (2026-12-25)
Context: eight services run the same image, and each had the same build section. `docker compose up --build` makes one target of every build section and builds the targets in parallel, so eight builds wrote the same tag at the same time. On Docker Desktop that ended with `driftguard-app:dev already exists`.
Decision: only `serving` has a build section. The other services name the image and have `pull_policy: never`, because no registry has it and a failed pull would hide that it was never built. `serving` is the one because the consumer and the orchestrator depend on it, so `up --build` for one of these two rebuilds the image as well.
Alternatives: build once with a separate command before `up` (rejected: `up --build` stays broken, and a stale image goes unnoticed), an image name per service (rejected: eight names for one image, and services of different versions after a partial build), a separate service that only builds (rejected: its container ends at once, and `up --wait` can take that for a failure).
Consequences: `docker compose build <service>` does nothing for the other services; a unit test keeps a second build section out. `docker compose run` for `bootstrap` or `producer` needs an image that is built already, which is the case once the stack is up.

## D-042: Programs use the servers in the settings and no others
Status: accepted (2026-12-25)
Context: two libraries replace a missing server by a local one. The Prefect client starts a temporary server in the calling process when its own settings hold no address, and MLflow opens a database file or a folder as a registry of its own. An `.env` of the first version has such a file as `MLFLOW_TRACKING_URI` and no `PREFECT_API_URL`. The integration tests then used these two instead of the running stack, and failed with errors from inside both libraries that did not name the cause.
Decision: the Prefect client always gets the address in the settings, and starting a server is switched off. The registry accepts only an http address. `make env` names every address in an existing `.env` that is not the local stack's, and leaves the line alone. The tests that drive the Compose stack use its published ports whatever the shell or `.env` says, and check every service that they talk to before the first test.
Alternatives: let `make env` rewrite the lines (rejected: the address of another server can be there on purpose), check the address when the settings are loaded (rejected: unit tests and offline evaluations need no registry and would stop on an old `.env`), let the tests follow `.env` (rejected: they kill containers of the local stack, so every other address is wrong).
Consequences: a wrong address is reported by the program that needs it, with the name of the variable. The value is not printed, because it can hold a password. The pinned FastAPI and SQLAlchemy versions can run neither a Prefect server nor an MLflow database store in this environment; both run in containers of their own.

## D-043: A source can replace single settings of the strategies
Status: accepted (2026-12-25)
Context: the false-alarm budget of 1% was chosen for Kyoto, where some months have about 1,400 normal events. A day of CICIDS2017 has about 300,000, so the same budget means 3,000 false alarms a day. The first model of this source also held out blocks of ten minutes, because an attack lasts about an hour there, but every retraining fell back to blocks of an hour.
Decision: the `policy` block of a source in `configs/data` replaces single values of `configs/recovery_policy.yaml`. The first model, every retraining, and the strategy read the settings through one function, which refuses names that do not exist. CICIDS2017 has a budget of 0.1% and blocks of ten minutes everywhere.
Alternatives: one budget for every source (rejected, see above), one policy file per source (rejected: copies of the shared values drift apart).
Consequences: the limits that start a retraining stay the same. With fewer false alarms the classifier also passes more events of unknown attacks: in E9 it finds 51% of the events of such an attack on average by itself, and 70% at a budget of 1%. The budget stays at 0.1%, because a change on this evidence would be a choice made on the test days. Kyoto and the results of E6 to E8 do not change.

## D-044: A detector that has learned normal traffic only runs beside the classifier
Status: accepted (2026-12-25), switched off by D-046
Context: the classifier learns the attacks in its labels. An attack of another family is caught if it resembles a known one, and passes otherwise. The segment hold does not fill this gap: without labels it needs a surge compared with weeks of traffic, and with labels it is a day late.
Decision: every model that a label-driven strategy trains for a source in `configs/novelty.yaml` comes with a detector, trained on the normal events of the same hours. It has two parts. A second LightGBM model tells normal events from mixed ones, which keep 50 to 95% of their columns and take the others from other normal events; an event that it calls mixed has an unusual combination of values. A table of quantiles counts how many powers of ten of the normal events stay below each value and adds this up over the ten most extreme columns. The first part cannot see extreme values, because no mixed event contains any, and the second one sees nothing else. Each part gets half of a budget of 0.1% of normal events, measured on the hours that also set the classifier's threshold. Both are files of the registered model version, so a promotion or a rollback changes classifier and detector together.
Alternatives: an isolation forest (rejected: on the tuning days it flags the most extreme attack and few events of the others), the distance to the nearest normal events (rejected: finds as much, but takes 50 ms for 256 events), an autoencoder (rejected: misses one of the brute-force attacks at the same budget), the classifier's settings for the first part (rejected: with 100 slow trees the share of an attack that is flagged goes from 5 to 100% with the seed), stretched values in the mixed events instead of the second part (rejected: flags several times as many normal events of the next day, and whether it finds the most extreme attack depends on the seed), a registered model of its own (rejected: two aliases would have to move in step).
Consequences: training takes about half a minute longer and scoring 256 events about 2 ms. The detector says that an event is unusual, not that it is an attack; new normal traffic is flagged until a model has learned from it, and an alert reports a rising share. E9 tests it on days that had been seen before it existed. Kyoto has none, because its normal traffic changes too much over the years.

## D-045: Held parts and unusual events share one review cap
Status: accepted (2026-12-25)
Context: reviewers have one capacity, whatever sends them events. The segment hold was evaluated with the verdicts on a sample of its part.
Decision: the scoring consumer sends an unusual event to review if the classifier passes it, as long as at most 5% of the day's events so far go there for all reasons together, first come, first served. The queue stores the reason of every review. In a held part, reviews count for the hold until its own limit is reached. The hold sees verdicts on its own reviews only, because unusual events are no sample of their part. An alarm of the classifier is not reviewed, since somebody looks at it anyway.
Alternatives: a cap for each reason (rejected: one of them would often be unused while the other is short), a limit for similar events (rejected for now: the detector does not know which events belong together), let the hold use every verdict (rejected: a few unusual attacks would make a sound part look unreliable).
Consequences: an attack with thousands of events uses up the cap, and what follows on the same day finds little room. Without a decision log there is no queue, and in a load test the window features are zero; in both cases events are flagged but not sent to review. Reviews from before this change belong to held parts, and the migration marks them so.

## D-046: The detector for unknown attacks is switched off
Status: accepted (2026-12-25)
Context: the protocol of E9 has three conditions and says that the detector is switched off if one of them fails. On Thursday and Friday of CICIDS2017 it finds 61% of the events of eight unknown attacks on average, and the classifier alone 51%. As many reviews nearest the threshold of the classifier find 57% when they are spread evenly over the day and 59% in the same minutes. The first difference is clear (+4.6 points, interval +1.0 to +8.3), the second is not (+2.2 points, interval -1.5 to +6.4), so the first condition fails. The other two hold. Four of the attacks set off the classifier anyway. The detector flags 75% and 81% of the events of the two port scans, but the cap leaves room for only a part of them, whatever chooses the events. The botnet looks normal to the detector too.
Decision: `sources` in `configs/novelty.yaml` is empty. No model is trained with a detector, and serving ignores one that is stored with a model. A unit test allows a source there only if the results file says that every condition holds. The code, its tests, the protocol, and the result stay as an experiment.
Alternatives: keep it on, because its reviews are worth their cost and beat those spread evenly (rejected: the rule was fixed before the run), change it and test it again on these days (rejected: they have now judged it), choose a higher cap or another budget from the sensitivity table (rejected: that would be tuning on the test days, and no row shows a lead of more than 4 points over the reviews in the same minutes), remove the code (rejected: it costs nothing while it is off, and another source could still pass the test).
Consequences: an unknown attack that the classifier passes is found when its labels arrive, or when its part of the traffic surges; D-047 adds a third way. The reviews that the detector did not clearly beat were spent in the minutes in which it had flagged something, so they used its timing. E9 therefore shows that it chooses events no better, and leaves open whether a rising share of unusual events is useful as an alarm.

## D-047: Events just below the threshold go to review on CICIDS2017
Status: accepted (2026-12-25), to be tested on Wikipedia edits
Context: without the detector (D-046) nothing looks for an attack that the classifier passes until its labels arrive. E9 also had two arms that spend as many reviews as the detector on the events nearest the threshold. The protocol fixed both before the run, as comparisons for the detector. One of them uses the detector's timing. The other one spreads its reviews evenly over the day, which a team without a detector could do; it finds 57% of the events of an unknown attack on average, and the classifier alone 51%. This is a reason to try such reviews and no proof that they help. The protocol set no criterion for this comparison, and the choice to use them was made after the result was known. Reviews can only add to what the classifier finds, so what counts is whether they are worth their cost, and for this arm that is not clear: it avoids 3.7 missed attacks per 1,000 events net of its reviews, with an interval from -3.7 to +10.4.
Decision: an event goes to review if the classifier passes it and its score reaches the review limit of the model. At most 1% of the normal events in the held-out blocks reach this limit (`review_budget`), and at most 0.1% raise an alarm. The recipe sets both limits on the same scores of the exported model and stores them with the version. The router returns the limit with every score, and the consumer marks the event with the reason `near the threshold`. The daily cap of 5% is shared with the held parts as in D-045. A source without a `review_budget` has no such reviews, also when its models store a limit. The width needs no new number, because 1% is the false-alarm budget of the other source. Of five widths from 0.3% to 5% it also had the highest net benefit on Monday to Wednesday, with the attacks of the tested day unknown to the model.
Alternatives: the arm of E9 as it is (rejected: it looks at ten minutes of traffic before it chooses, and it reviews the same share of a day without an attack), the highest scores of the last ten minutes (rejected: on the tuning days fewer of its reviews show an attack), alarms at a budget of 1% (rejected: 3,000 false alarms a day, see D-043), no such reviews until Wikipedia has been tested (rejected: the cap bounds their cost, and one setting switches them off).
Consequences: on a day like those of the training, a little less than 1% of the normal events wait for a person. After a break, much of the new traffic can lie just below the threshold until a model has learned enough of it; the reviews then reach their cap. An attack that scores below the limit is missed: on Wednesday this is most of Heartbleed, 11 events that the arm of E9 would find. Kyoto has none, because the same number of reviews avoids more wrong decisions in held parts there (E7, E8). E10 stores the comparison of the widths on Monday to Wednesday: 1% has the highest net benefit of the five, 4.7 missed attacks avoided per 1,000 events when every event asks for itself, and the interval includes zero (-1.4 to +10.8). As many reviews spread evenly over the day find more of an unknown attack there (64% instead of 55%) for a net benefit of 1.4. E9 is no test of this rule: the rule is not one of its arms, and its days have been used. The test is Wikipedia, which nobody has scored, and its protocol fixes the criterion before the run. When the recovery strategy resets a threshold, the review limit stays as it was until the next model.

## D-048: Near-identical events in review form a group, and one answer covers it
Status: accepted (2026-12-26), measured by E10
Context: a flood or a scan sends thousands of nearly equal flows, and each of them waited for an answer of its own. A shared answer saves this work, but a wrong one spoils every event that it covers.
Decision: events belong to a group if they have the reason, the model, its decision, and the traffic type in common and five sizes lie in the same range (duration, packets and bytes in both directions; a range spans a factor of 4). A group asks when it starts, and again each time it has grown tenfold since its last question. An answer decides the events that wait and later ones up to the next question, so it never counts for more than ten times what the reviewer could see. A pause of 60 minutes ends the group. If the reviewer is not sure, the model's decision stands. An answer can be changed: the new one is stored next to the old one and decides the same events again. The columns and values are in the `reviews` block of a source config, and a source without `groups` asks about every event by itself. The scoring consumer runs the rule, because the published prediction says whether the event waits. It keeps the running groups in Redis and routes a batch in an optimistic transaction, so two consumers do not open the same group twice.
Alternatives: group by source and destination address (rejected: on Wednesday normal traffic and an attack pass between the same two hosts, and the answer about the first event would have counted for the attack), by the same score (rejected: one score can belong to normal events and to an attack), wider ranges (rejected: with a factor of 16 a flood shares its group with normal events), one answer for good (rejected: a group that begins with normal traffic can turn into an attack), group in the database after scoring (rejected: whether the day still has room must be known when the event is scored).
Consequences: the values were found on Monday to Wednesday of CICIDS2017. E10 reports the ways to group and other values on these days, so it is no test; Wikipedia will be. The rule needs one question for 28 events there and decides 0.096% of them wrongly, only just inside the limit of 0.1% that the protocol sets (interval 0.03% to 0.28%). If it had failed, sizes and addresses together would be in use, with 0.01% decided wrongly for 2.2 times the questions. Groups by address decide 12% wrongly. Addresses stay out of the log: a reviewer sees salted keys, which only tell hosts apart. For the segment hold an answer counts once for every event of its group.

## D-049: The limit on reviews counts questions on CICIDS2017
Status: accepted (2026-12-26), kept after E10
Context: at most 5% of a day's events could go to review (D-045). With groups that is no longer the work of the reviewers, and it still cuts off a flood, whose first events use up the day.
Decision: on a source with groups a day begins with room for 50 questions, and every 1,000 events bring one more. This replaces the cap in events there. Held parts and single events still share the limit, first come, first served. Events whose question finds no room stay with the model until there is room. `docs/review-groups.md` fixes two conditions before E10 runs: fewer answers on every day, and no smaller share of the unknown attacks found. If one of them fails, the source returns to the cap in events.
Alternatives: a fixed number of questions per day (rejected: a quiet morning could use it up before an attack in the afternoon), one question per 1,000 events but at least 50 (rejected: once the first 50 are asked there is no room until event 50,000, and on Wednesday the first attack runs before that), both limits together (rejected: the cap in events would still cut off a flood that costs four answers), the same limit for Kyoto (rejected: E7 and E8 measured the segment hold with the cap in events).
Consequences: the 50 questions at the start give small streams enough room; without them a demo day of 1,500 events could ask one question. An answer about a large group decides more than any single answer did before, which is why a group asks again. E10 ran once after this was written, and both conditions hold: 386 answers a day instead of 7,136, and 3.9 points more of an unknown attack found (interval +0.8 to +7.4). A reviewer's mistake counts for a whole group: when one question in ten is answered wrongly, 19% of the events are decided wrongly, against 10% with an answer for every event.

## D-050: Changes of the decisions are numbered in the order in which they become visible
Status: accepted (2026-12-26)
Context: a system that acts on decisions has to hear about those that people make later. Two transactions that run at the same time can become visible in another order than they began, so a reader that remembers a time or a serial number can miss one. An answer that arrives while new events of its group are being stored must not miss them either.
Decision: the transactions that change the decisions of a source take turns, by an advisory lock in Postgres, and each gets the next number. The number is stored with every decision that the transaction adds or changes, and `GET /decisions?after=` returns the decisions in this order. An event in review appears without a decision, and again once it has one. Every answer is a row of its own in `review_answers`.
Alternatives: a serial column (rejected, see above), a reader that stays a few seconds behind (rejected: a slow transaction is still missed), a topic with the final decisions (rejected: the message and the answer would have to be one transaction).
Consequences: one transaction at a time writes the decisions of a source. An answer about a large group rewrites the number of each of its decisions. `/groups` and `/status` replace the endpoints `/reviews` and `/strategy`.

## D-051: ONNX Runtime runs without its telemetry
Status: accepted (2026-12-26)
Context: the official builds of ONNX Runtime 1.31 report their use to Microsoft by default. A process does so as soon as it imports the library, and it keeps an identifier of the machine. driftguard scores network traffic on the machine of its user, who has not agreed to that.
Decision: `driftguard/__init__.py` sets `ORT_DISABLE_TELEMETRY=1`, and the application image sets it for everything that runs in it. Python loads the package before any of its modules, so the variable is there before the library is. Only modules of the package may import ONNX Runtime, and a test checks that.
Alternatives: `disable_telemetry_events()` (rejected: the library has reported its start by then), only the image (rejected: scripts and tests run outside it), a build of ONNX Runtime without telemetry (rejected: one variable does the same).
Consequences: whoever wants the telemetry has to change the code, because the package sets the variable whatever its value was.

## D-052: People sign in to the review service with accounts of two roles
Status: accepted (2026-12-26)
Context: everybody used the admin token, and the name in an answer was whatever the caller wrote. A page in a browser cannot keep such a token to itself. Since an answer can decide thousands of events (D-048), it has to be known who gave it.
Decision: accounts are rows of the decision log database. A command that runs inside the stack makes them, and the person types the password there. A reviewer answers questions, a viewer only reads, and neither can change a model. A password is stored as a scrypt hash (N = 32,768, r = 8, p = 3: 32 MB and about 0.1 s for a check). Signing in gives a random token for 12 hours in an HttpOnly cookie with SameSite=Strict; the database holds its SHA-256 only. After five wrong passwords in a row a name is locked for 15 minutes, whether it exists or not. An answer carries the name of the account. Browsers send the cookie from every port of a host, so an answer is refused if another page has sent it. The admin token stays for scripts, which have to say who decided.
Alternatives: the admin token typed into the page (rejected: no names, and any script in the page could read it), single sign-on (rejected: a stack on one machine has no identity provider), signed tokens without a table (rejected: signing out or removing an account would not end them), a lock until somebody lifts it (rejected: whoever can reach the page could lock everybody out).
Consequences: a forgotten password needs somebody with access to the stack. Passwords are checked one after the other, so many attempts at once make signing in slow for everybody. Over plain HTTP the cookie is not marked Secure, so the page needs TLS in front of it before it is used over a network.

## D-053: The review screen is a static page of the review service
Status: accepted (2026-12-26)
Context: reviewers have to see why events wait and to answer with few movements, on whatever screen they have.
Decision: the page is written in React and TypeScript and built by Vite into static files, which the review service serves next to its API. There is no component library. The types of the API are generated from it and checked in CI. A content security policy allows nothing from elsewhere. The page asks for news every 10 seconds, and an open question does not change by itself. An answer names the question number that was shown, so one about an older state of the group is refused.
Alternatives: pages rendered on the server (rejected: single keys, a list that stays up to date, and an answer without losing the place need scripts anyway), a web server of its own (rejected: another container and another origin for three static files), a component library (rejected: the page is a list, two tables, and three buttons), a connection that pushes news (rejected: questions arrive minutes apart, and asking again needs no state).
Consequences: building the image needs Node and the npm registry; both stay in a build stage. Every npm package has an exact version, and none may run a script of its own while it is installed. Browsers from before the middle of 2023 may not show it.

## D-054: Prefect and Grafana do not report their use
Status: accepted (2026-12-26)
Context: both send reports to their makers by default. The Prefect server sends its version, its platform, and an identifier of its database every ten minutes. Grafana sends counters once a day, for example of its dashboards and errors. As with ONNX Runtime (D-051), whoever runs the stack has not agreed to that.
Decision: `PREFECT_SERVER_ANALYTICS_ENABLED` and `GF_ANALYTICS_REPORTING_ENABLED` are `false` in the Compose stack and in the cluster. A unit test checks the four places, and that the pinned Prefect version knows its variable.
Alternatives: block both addresses in the network (rejected: each has a switch, and a blocked report looks like an error in the log).
Consequences: Grafana still asks grafana.com for new versions of itself and of its plugins. By its documentation these requests carry no data about its use.

## D-055: MLflow is published on port 5001
Status: accepted (2026-12-27)
Context: on a Mac the AirPlay receiver listens on port 5000. Docker then cannot publish the port, or a request to `localhost` reaches AirPlay, which answers with status 403.
Decision: the Compose stack publishes MLflow on port 5001 of the host. Inside the stack it stays on 5000. A unit test keeps every service off the two AirPlay ports.
Alternatives: ask Mac users to switch AirPlay off (rejected: the first start fails before they read it), a port from an environment variable (rejected: every program on the host would have to know it as well).
Consequences: an `.env` from before this change names the old port. Programs on the host then do not find MLflow, and `make env` names the line. The services in Docker and the tests against the stack do not read it.
