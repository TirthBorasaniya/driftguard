# Design decisions

Each entry follows the template in the project conventions. Dates are the day the decision was
taken during the v2 build.

## D-001: Package layout `src/driftguard/` and removal of the flat layout
Status: accepted (2026-10-14)
Context: the first version used a flat `src/<module>` layout whose consumer embedded training, and its tests targeted Prefect 2 and Great Expectations 0.18 APIs that do not exist in the pinned environment.
Decision: rebuild under `src/driftguard/` with the layout of the specification and port only the useful logic (threshold calibration, class weighting, ONNX export).
Alternatives: restyle the old modules in place (rejected: the consumer's training path is the defect being removed and old tests would keep CI red).
Consequences: history before the rebuild is only in git; no test from the first version survives.

## D-002: uv with exact pins and a lockfile
Status: accepted (2026-10-14)
Context: the first version pinned most packages but had no lockfile and a broken local environment.
Decision: `pyproject.toml` pins every runtime and dev dependency to an exact version and `uv.lock` records the resolution for Python 3.11.
Alternatives: pip with `requirements.txt` (rejected: no lock of transitive dependencies), Poetry (rejected: heavier for this use).
Consequences: upgrades happen in dedicated commits; Feast caps `redis` below 5.

## D-003: Idempotency with claim leases
Status: accepted (2026-10-14)
Context: a plain `SET NX` before scoring loses events if the consumer dies after claiming them but before producing predictions, which the kill-and-restart test would expose.
Decision: claim `dg:seen:{event_id}` as `pending:<owner>` with a 30 s lease, mark it `1` with a 48 h TTL after predictions are flushed and before the offset commit, and reclaim a pending key whose lease expired.
Alternatives: `SET NX` with the final TTL up front (rejected: loses events on a crash), Kafka transactions (rejected: ties scoring, Redis, and an HTTP call into one transaction that cannot be made atomic).
Consequences: after a crash, redelivered events wait up to one lease before they are reclaimed; a done key is a durable duplicate marker for 48 h.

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
Alternatives: model files baked into images (rejected: promotion would be a rollout), a separate rollout service (rejected: a thirteenth service with no extra guarantee).
Consequences: shadow pairs live in the controller's memory, so a restart during shadow restarts the collection.

## D-006: Partitioned parquet behind the Feast PushSource
Status: accepted (2026-10-14)
Context: the specification asks the first build hour to test whether Feast's file offline store accepts `ONLINE_AND_OFFLINE` pushes. Measured with Feast 0.49: it works only for a single-file batch source and rewrites that whole file on every push; a partitioned directory source fails.
Decision: push features online through a `PushSource`, and append the same rows to date-partitioned parquet that is the PushSource batch source, which keeps the training-serving guarantee (training reads the served values with point-in-time joins).
Alternatives: push to a single parquet file (rejected: O(file) rewrite per batch), a database offline store (rejected: another service).
Consequences: offline rows are written by the consumer rather than by Feast; a test records the Feast behavior.

## D-007: Asynchronous retraining through a Prefect deployment
Status: accepted (2026-10-14)
Context: synchronous retraining inside the consumer reduced throughput from about 250 to about 64 msg/s.
Decision: the monitor publishes drift events; the orchestrator submits the `retrain/retrain-on-drift` deployment with `timeout=0` and a concurrency limit of 1 with collision strategy `CANCEL_NEW`.
Alternatives: a thread pool inside the consumer (rejected: shares CPU with inference), Celery (rejected: a second orchestration system).
Consequences: retraining no longer blocks ingestion; promotion becomes eventually consistent.

## D-008: Threshold selection
Status: accepted (2026-10-14)
Context: the specification asks for "the lowest threshold that reaches `target_recall`". Read literally, the lowest threshold of all reaches recall 1.0 and is useless.
Decision: scan thresholds from high to low and take the first at which recall reaches the target, which is the strictest threshold that meets it and so maximizes precision under the recall floor.
Alternatives: the lowest threshold overall (rejected: trivial), a fixed 0.5 (rejected: ignores class imbalance).
Consequences: the threshold is chosen on a validation slice only and stored with each model version.

## D-009: Great Expectations bounds fitted once
Status: accepted (2026-10-14)
Context: bounds that move to make a run pass defeat the check.
Decision: `scripts/fit_gx_bounds.py` fits per-feature bounds at the 0.1 and 99.9 percentiles of the initial reference data once, writes them to `configs/data/<dataset>_gx_bounds.json`, and refuses to overwrite without `--o-force`; at least 99% of rows must lie within bounds. Bounds are never loosened.
Alternatives: refit on every window (rejected: hides drift), hard min and max (rejected: one outlier fails everything).
Consequences: the bounds file is committed after the first real fit; CI uses synthetic bounds that are never committed. The monitor does not use these bounds (D-022); only the training flow does.

## D-010: Monitor windows over two streams
Status: accepted (2026-10-14)
Context: flows and predictions arrive on different topics at different times.
Decision: count windows close when both streams have filled the same index range; Kyoto month windows close after 1,000 later events in both streams, and later arrivals for a closed month are counted as late.
Alternatives: join flows and predictions by event id (rejected: needs unbounded state for the join).
Consequences: a stalled stream stalls window closing.

## D-011: Per-event stream feature computation in event-time order
Status: accepted (2026-10-14), revised (2026-10-15) after review
Context: the first implementation computed unique counts, mean bytes, and SYN share once per source per poll batch, and pruned all window state by the newest event of the batch before any read. Review reproduced two defects: early events in a long batch got undercounts (even 0 for their own flow; 57% of 500-event batches in the CICIDS2017 stream span more than 15 s), and unique counts changed for 85 to 98% of rows when the poll size changed from 500 to 37.
Decision: process each batch in event-time order and, for each event, write its state and then read its features inside one pipeline; prune once per key after all reads. Counts use `ZCOUNT (t - w, t]`; unique counts, mean bytes, and SYN share use the up to six 10 s buckets ending at the event's own bucket.
Alternatives: batch-level reads (rejected: depends on Kafka poll boundaries and looks ahead, contradicting the determinism guarantee), a separate offline reimplementation (rejected: two implementations can disagree).
Consequences: about 18 Redis commands per event instead of a few per batch, so the throughput cost of stream features (E3 features on and off) is higher than the specification's note about per-batch merges anticipated; features are identical for any batch split of an in-order stream.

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
Status: accepted (2026-10-15), revised after the first E1 run
Context: the first E1 run used a random stratified 10% of the training days for threshold selection and produced validation PR-AUC of about 1.0 and thresholds near 0.99999. Random slices put a temporal neighbor of every fit row into validation, and a newest-slice validation (as retraining uses) is unusable here because the last 60,000 training rows hold 7 attacks.
Decision: hold out whole contiguous blocks of the stream (every 10th block of 5,000 flows) for threshold selection. Test days stay untouched.
Result: blocked validation is the methodologically safer split but did not change the outcome: the threshold stayed at 0.999998 and validation PR-AUC stayed at 1.0. Leakage between fit and validation was therefore not the cause of the extreme threshold; see D-019 for the cause.
Alternatives: random slice (rejected: leaks neighbors), newest slice (rejected: 11 positives).
Consequences: validation contains only attack families seen in training, so recall on unseen families at the stored threshold can be low; E1 reports it per family.

## D-017: Load-test switch for stream features
Status: accepted (2026-10-14)
Context: E3 must report the throughput cost of stream features.
Decision: `STREAM_FEATURES_MODE=off`, read by the consumer, replaces the behavioral features with zeros so the request shape and the model input are unchanged while the Redis window work disappears. It is documented as load-test only.
Alternatives: a second model without the features (rejected: changes the scoring cost being compared).
Consequences: results produced with the switch off are keyed `stream_features=off` in the E3 file.

## D-018: Kubernetes validation without a cluster
Status: accepted (2026-10-15)
Context: a kind cluster is heavy and must run alone.
Decision: CI validates the chart with `helm lint`, `helm template`, and kubeconform using CRD schemas for Strimzi, KEDA, and the Prometheus Operator, and a nightly job runs a reduced E3b on kind with synthetic data.
Alternatives: no manifest validation outside a cluster (rejected: errors would surface only at install time).
Consequences: kubeconform downloads CRD schemas at CI time.

## D-019: Model capacity chosen so the threshold keeps headroom below 1.0
Status: accepted (2026-10-15)
Context: with 400 trees, seen attackers score within about 3e-6 of 1.0, so the threshold that reaches recall 0.95 sits in a saturated tail. A seen family (SSH-Patator) with median 1 minus score of 5e-6 fell just past it and had recall 0.000, while a 100-tree model recovered it. The stored threshold was brittle to score shifts far smaller than any real drift. This was found by inspecting E1 output, which included test-day per-family recall, so the investigation saw test data.
Decision: choose `n_estimators` by a criterion fixed before the final choice and evaluated on validation only: the largest of {50, 100, 150, 200, 300, 400} (learning rate 0.05) whose blocked-validation threshold has at least 1e-3 of headroom below 1.0. That is 100 (headroom 5.5e-3; 150 trees gives 4.9e-4). Training also records `threshold_headroom` and logs a warning below 1e-3.
Alternatives: keep 400 trees and report the brittle operating point (rejected: the per-family recall would reflect float saturation, not the model), calibrate scores after training (rejected: adds a stage with no spec support), choose the count from test-day recall (rejected: tuning on the evaluation).
Consequences: validation ranking is unchanged (PR-AUC about 1.0); the contamination caveat above is disclosed in the README limitations.

## D-020: KSWIN on a subsampled score stream (policy version 4)
Status: accepted (2026-10-15)
Context: the first E2 smoke run (2 seeds, 24 windows) showed `kswin_score` flagging 68 to 92 of every 100 stationary windows and the combined policy raising 15 to 26 false alarms per 100 windows, about one spurious retraining trigger every four to five windows. Cause: KSWIN runs a KS test per update, so a 5,000-event window holds thousands of overlapping tests at alpha 0.005; on stationary continuous scores it fired about 4 times per 5,000 events in 40 of 40 windows. A window-level count threshold cannot fix this: KSWIN resets after each detection, and its count under a persistent strong shift (about 6 per 5,000 events) was no larger than under the null (about 4).
Decision: keep the specified parameters (alpha 0.005, window 500, statistic 100) and feed KSWIN one score in `stride` events, with stride 100 (`kswin.stride`), so a window holds about 50 tests. The policy version is 4 because the semantics of `kswin_score` changed. Measured on beta-distributed scores: 4.8% of stationary windows flagged, a strong shift detected in the first window in 8 of 8 runs, a mild shift within two windows in 6 of 8.
Alternatives: a calibrated detection-count limit (rejected: no power, see above), feeding window means (rejected: needs hundreds of windows of history), dropping KSWIN (rejected: the specification requires it).
Consequences: KSWIN needs about 50,000 events before its first test; the strided stream spans more event time than the specification's wording implies. E2 reports the resulting rates.

## D-021: E2 applies the same GX suite as the deployed monitor
Status: accepted (2026-10-15), see D-022 for the suite
Context: the deployed monitor blocks any window that fails its Great Expectations suite and pauses retraining, but E2 originally ran the policy with no suite, so its combined-policy delay and miss rate described a system that does not exist.
Decision: E2 builds the monitor's validator for each dataset (D-022) and runs the policy with it. Each shift reports the clean-window failure rate (failures per 100 windows before onset) and the share of windows blocked after onset next to the policy rows.
Alternatives: leave E2 without GX (rejected: misreports the system).
Consequences: E2 takes longer (about 0.5 s per window for the suite).

## D-022: The monitor's GX suite checks data quality, not distribution
Status: accepted (2026-11-03) for the monitor and, by owner decision, for the training flow
Context: the first design used one validator with bounds fitted once at the 0.1 and 99.9 percentiles of the reference (tolerating 1% of values outside) in both the monitor and the training flow. The reduced E2 run blocked 100% of post-onset windows for every covariate shift on both datasets, even at factor 1.2, so the combined policy detected none of them although PSI alone caught each within one window. That contradicts SPEC 10 (an injected covariate shift must produce a drift event within 5 windows). Measured on real CICIDS2017 with bounds fitted on Monday and Tuesday: the newest 60,000 flows of Wednesday pass, but windows from Thursday and Friday, the days with new attack families, fail (2 to 10 of 83 features outside tolerance). Percentile bounds cannot tell broken data from drifted data.
Decision for the monitor: the suite checks only data quality: every feature finite, non-null, and within the physical limits in the dataset config (ports up to 65535, non-negative durations and counts), with no tolerated violations (`gx.monitor_mostly: 1.0`) and a minimum row count. On real windows 0 of 80 failed (both datasets); windows with a negative, null, or infinite value fail. The specification defines no bounds for the monitor's suite, so this does not loosen a specified bound.
Decision for the training flow (owner decision, 2026-11-03): `gx.training_bounds` is `physical_bounds` for both datasets. SPEC 6.2 prescribes bounds fitted once at the 0.1 and 99.9 percentiles; with them the retraining flow ended as `rejected_data_quality` on drifted windows such as the Thursday and Friday ones above. Percentile bounds measure distribution shift, which is the job of the drift detectors; the validation gate exists to catch invalid data, not legitimate drift. This departs from the literal SPEC 6.2 bounds and SPEC.md is not edited, so the departure is recorded here and in `.planning/AUDIT.md`.
Percentile bounds are kept as a reported monitoring signal. The fitted bounds file (`configs/data/<dataset>_gx_bounds.json`, fitted once, never refitted) still feeds a second suite in the monitor that emits `gx_percentile_failure` and `gx_percentile_failed_features` per window and the counter `driftguard_gx_percentile_failures_total`. The signal never enters the policy and never pauses retraining. `scripts/report_gx_percentile_windows.py` counts, over the real streams, how many windows would have failed the percentile bounds and writes `results/gx_percentile_windows.json`; that file is the only source of the number.
Alternatives: loosen `gx.mostly` until real drift passes (rejected: arbitrary, and it weakens the check), apply physical bounds in training by default (deferred to the decision above).
Consequences: retraining on drifted windows is no longer rejected by the percentile check, so E4 exercises the promotion gate on the data it was built for. Bounds that would have rejected a window are visible as a signal instead of silently blocking. Genuinely broken data (null, infinite, negative durations, ports above 65535) still ends a run as `rejected_data_quality`.

## D-023: Change-point detections are latched for the debounce span (policy version 5)
Status: accepted (2026-11-03)
Context: ADWIN and KSWIN are change-point detectors. Each fires once at the change and then adapts to the new level, so a persistent shift produces one flagged window, not a run of them. The policy requires `debounce_windows` (2) consecutive flagged windows, so a shift visible only to a change-point detector could never be emitted. The reduced E2 smoke showed this: the CICIDS2017 prior shift to 10% attack rate was detected only by ADWIN and 0 of 2 shifts produced a drift event.
Decision: a detection by `adwin_error` or `kswin_score` keeps its signal flagged for `debounce_windows` windows, counting the window in which it fired. Two consecutive flagged windows therefore follow from a single detection, and the debounce rule is unchanged for threshold signals (`psi_max`, `psi_share`, `drift_share`, `score_psi`). Latches are cleared when an event is emitted and when a model is promoted, and they expire on schedule through a window that fails the GX suite (data quality never extends a latch). Severity is computed from the latched state, so a latched ADWIN detection still yields HIGH. The policy version is 5 because the semantics of a flag changed.
Alternatives: accept the literal debounce rule (rejected: it makes ADWIN unable to trigger retraining alone, and ADWIN is the only signal that sees label-conditional change), lower `debounce_windows` to 1 (rejected: weakens debounce for the noisier threshold signals), latch for a longer span (rejected: delays nothing and lengthens the effect of a false detection).
Consequences: a single ADWIN or KSWIN detection can now emit an event once `min_labeled` and the cooldown allow it, so those detectors' false-alarm rates enter the combined policy directly. They are statistically controlled (ADWIN delta 0.002, KSWIN alpha 0.005 with the stride of D-020), and E2 reports the combined false alarms per 100 no-drift windows under policy 5.

## D-024: The Strimzi operator runs in its own namespace and every kind install is idempotent
Status: accepted (2026-11-06)
Context: the k8s-nightly job failed at the Strimzi install with "rolebindings strimzi-cluster-operator, strimzi-cluster-operator-watched, and strimzi-cluster-operator-entity-operator-delegation already exist". `k8s_up.sh` installed the operator into `driftguard` with `watchNamespaces={driftguard}`. The chart (0.45.0) creates RoleBindings in its release namespace and again in every watched namespace, so naming the release namespace as watched renders those three twice. Rendering the pinned chart with `helm template` reproduced exactly those three duplicates.
Decision: the operator is installed into a dedicated `strimzi` namespace and watches only `driftguard`. The rendered chart then has no duplicate resource. All five releases use `helm upgrade --install`, and namespaces are created with `kubectl create namespace --dry-run=client -o yaml | kubectl apply -f -`, so a re-run converges. `make k8s-validate` renders the Strimzi chart with the namespaces and version taken from `k8s_up.sh` and fails on any duplicate (kind, namespace, name), which `helm template` and kubeconform do not report.
Alternatives: drop `watchNamespaces` so the operator watches its own namespace (rejected: couples the operator to the application namespace and hides the same mistake if a watch list is added later), keep one namespace and remove the duplicate RoleBindings by hand (rejected: a patched release drifts from the chart).
Consequences: the operator pods run in `strimzi`, the Kafka cluster and its bootstrap service stay in `driftguard`, so the KEDA trigger and the application settings are unchanged. The workflow triggers are unchanged.

## D-025: Stack workflows run on manual dispatch only until one manual run passes
Status: accepted (2026-11-06)
Context: CONVENTIONS section 3 runs `integration.yml` on manual dispatch and nightly, and the specification asks for a nightly kind job. The k8s-nightly job failed at its first run (D-024), and neither stack workflow has ever completed a run.
Decision: `integration.yml` and `k8s-nightly.yml` keep only the `workflow_dispatch` trigger. The cron schedules return in a dedicated commit after a manual run of each workflow passes. This deviates from the convention for now and `.planning/AUDIT.md` lists it.
Alternatives: keep the schedules (rejected: a workflow that fails on every run must not remain, per CONVENTIONS section 3, and nightly failures are noise until the first manual pass), delete the workflows (rejected: the integration and kind evidence in the specification needs them).
Consequences: no automatic nightly signal for the Compose and kind stacks until the schedules are restored.

## D-026: The application image runs as the host uid and gid
Status: accepted (2026-11-06)
Context: the first integration.yml run failed in bootstrap with `PermissionError: [Errno 13] Permission denied: '/app/results/promotions.jsonl'`. The image created its service user with the fixed uid 10001, while `./results` is a bind mount owned by the user that runs Compose. Docker Desktop on macOS maps ownership so the mismatch is invisible there; on a Linux runner (uid 1001) the container user cannot write the directory.
Decision: `app.Dockerfile` takes `APP_UID` and `APP_GID` build arguments (default 10001) and creates the service user with them, refusing 0. `docker-compose.yml` passes `HOST_UID` and `HOST_GID`, the Makefile exports the current user's ids, and the workflow exports the runner's before it builds. The workflow and `make up` create `data/raw`, `data/processed`, and `results` first, because Docker creates a missing bind-mount source owned by root. No directory is made world-writable.
Alternatives: set `user: HOST_UID:HOST_GID` at run time (rejected: the `app_data` named volume copies its ownership from the image, uid 10001, so a process running as another uid still cannot write it), a named volume for results in CI (rejected: it hides the mismatch in CI only, and developers read `results/` on the host), `chmod 777` on the mount (rejected: widens permissions).
Consequences: the image is built per user; the default stays 10001, which the Kubernetes chart (`runAsUser: 10001`, `fsGroup: 10001`) and `docker build` in `k8s_up.sh` keep using. The same log also showed two defects fixed in the same change: the ONNX export declared the `label` output with a fixed shape of 1, so ONNX Runtime warned on every batch of another size (the converter output now gets a dynamic `batch` axis), and GitPython warned at startup because the image has no git binary (`GIT_PYTHON_REFRESH=quiet` in the image environment).

## D-027: An alias move is stored before it is applied
Status: accepted (2026-12-24)
Context: `promote` changed three aliases, the rollout mode, and the log in five separate writes. A crash after the champion alias had moved left the challenger alias and the `canary` mode in place, so the restarted controller promoted a second time and overwrote `previous_champion` with the new model. Rollback then restored the model it was meant to remove. A crash inside `decline` left an active mode with no challenger, and every later drift event ended as `skipped_active_rollout`. A retraining run that failed to start shadow left a challenger alias, and every later run ended as `skipped_active_challenger`. Unit tests reproduce all three.
Decision: the controller writes the complete move to `dg:rollout:{dataset}:pending` in Redis before the first alias changes, and its next step finishes a move it finds there. Every write in a move can be repeated, and the mode change that ends the stage deletes the stored move in the same transaction. Rollback writes the mode first, which cancels an interrupted promotion, and clears `previous_champion` last, so that it can be repeated. A challenger alias blocks retraining only while a shadow or canary stage is active.
Alternatives: infer an interrupted promotion from the aliases (rejected: a half-finished rollback can leave the same pattern), only reorder the writes (rejected: a crash after the first write still loses the older rollback target), a workflow engine (rejected: another service for five writes).
Consequences: after a crash the log can hold the same move twice, the second entry marked `resumed`. A rollback and a promotion that run at the same moment in different processes are still not serialized. The recovery is covered by unit tests only; it has not been exercised on the live stack.
