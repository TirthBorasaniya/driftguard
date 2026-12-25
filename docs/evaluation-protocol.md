# Evaluation protocol for the recovery policy (E6)

The first question: does a policy that waits, resets the threshold, or retrains on evidence keep a
model as good as monthly retraining does, with fewer model changes? The second: does its judgement
add anything to retraining as soon as labelled errors pass a limit? This document fixes the
settings, metrics, and success criteria. `configs/eval/e6.yaml` holds the same values for the code.
Both are committed before the final run and do not change after it.

## Order of work

1. `make eval-e6-tune` replays 2006 to 2010, tries every setting of the grid, and writes
   `results/e6_tuning.json`. Later events are not loaded.
2. The chosen settings go into `configs/recovery_policy.yaml`, and both files are committed.
3. `make eval-e6` replays 2006 to 2015 once with these settings and writes
   `results/e6_recovery.json`. It refuses to start when the tuning result is missing or comes from
   another evaluation config, when the policy config differs from the tuned one, or when tracked
   files have uncommitted changes.

If a criterion fails, the result is reported as it is. The settings are not tuned again on later
years.

## Data

Kyoto 2006+ (AnoShift subsets) in event-time order.

| Years | Use |
|---|---|
| 2006, 2007 | History: trains the model that serves first |
| 2008 to 2010 | Tuning: choice of the recipe and the policy settings, and the monthly targets |
| 2011 to 2015 | Report |

The report years are **not** an untouched test. Their monthly attack shares, their breaks, and an
older model's scores on them were looked at while the policy was designed. An untouched test needs
other data (last section).

A segment is a combination of protocol and service, for example `tcp/smtp`. Each source defines its
own segments in `configs/data/<source>.yaml`; the code does not know their meaning.

## Replay

- Events are served day by day. An arm acts at the start of a day, before that day's events.
- The label of an event arrives 2,000 to 10,000 events later (uniform). Monitoring, training, and
  comparisons read only labels that have arrived. A unit test replaces everything after a cut-off
  and requires identical decisions, models, and actions before it.
- Every arm serves the same events. A seed sets the label delays, the LightGBM seed, and the
  monitoring sample. Tuning uses 3 seeds, the final run 5.

| Arm | Retrains | A new model serves |
|---|---|---|
| Never retrain | never | |
| Monthly, always deploy | first day of a month | at once |
| Monthly, ranking gate | first day of a month | if it wins a trial |
| Quarterly, ranking gate | first day of a quarter | if it wins a trial |
| Error-triggered, ranking gate | as soon as a window of labelled events is past a limit | if it wins a trial |
| Live policy | on drift signals of a closed month (`configs/drift_policy.yaml`) | if PR-AUC improves by 0.01 on 3,000 shadow events |
| Recovery policy | when confirmed errors cannot be fixed by the threshold | if it wins a trial |

All arms share one recipe (recent days, a row limit per class, every fifth day held out for the
threshold), so that they differ only in when they act and in what a new model has to show. The live
policy keeps its own recipe and runs without its canary stage, whose guardrails check latency,
errors, and the share of alarms.

A trial compares both models on events that arrive after the training. It looks at 200 and at 1,000
events per class, or at the deadline of 14 days. A model wins when it gains on ROC-AUC or on recall
at the false-alarm budget and loses on neither, by 97.5% intervals. A replaced model stays available
for 14 days and returns if it wins a trial of its own.

The arms with a ranking gate follow the same rules as the recovery policy: the same labelled
windows, at most 500 labels per class and day, the same trials, and the same return of a replaced
model. The scheduled ones read labels only while two models are compared.

Error-triggered retraining is the recovery policy without its judgement. It has the same limits, but
it does not wait for a confirmation, does not try a new threshold, gives no explanation, and never
asks a person. After a refused model it retrains on the next window that is past a limit.

## Settings

Fixed: a false-alarm budget of 1% of normal events, windows of at least 200 labelled events per
class, a maximum wait of 14 days, two refused models before a person is asked, 14 days of
probation.

| Tuned | Values | Chosen for |
|---|---|---|
| Training window | 30, 60, 90, 180 days | highest mean monthly ROC-AUC of *monthly* retraining |
| Rows per class | 20,000, 60,000 | same |
| False-alarm limit | 2%, 3%, 5% | fewest model changes of the policy within 0.005 ROC-AUC of monthly retraining; if none is that close, highest ROC-AUC |
| Accepted recall drop | 0.05, 0.10, 0.20 | same |
| Days to confirm | 3, 7 | same |

The recipe is chosen for the baseline, not for the policy. The final run also reports every setting
of the grid on the report years, with one seed, to show how much the result depends on them.

## Metrics

Monthly values are averaged with equal weight per month.

- **ROC-AUC** of the served scores. Scores of different models are not comparable, so events are
  grouped by the model that served them, and groups are weighted by their pairs. Groups with fewer
  than 100 events of a class are left out, and the share left out is recorded.
- **Recall at the budget**: recall with the threshold set so that 1% of the same month's normal
  events alarm.
- **False alarms and recall as served**: the share of normal events that raised an alarm at the
  threshold in use, their number, and the share of attacks caught. Only these two show the effect of
  a threshold reset, because ROC-AUC and recall at the budget do not depend on the threshold in use.
- **AUPRC** only next to the attack share, because it depends on it.
- **Months below target**: below the median month of monthly retraining in the tuning years minus
  0.05 (ROC-AUC) or 0.15 (recall at the budget).
- **Recovery time**: days from a break until ROC-AUC over the next 7 days is at the target. A break
  is the first day of a listed month on which the mix of normal traffic over the next 3 days has
  made half of that month's largest change against the 28 days before. The months are April and
  November 2009 (tuning) and June 2013 and August 2014 (report).
- **Model changes**, **trainings**, **threshold resets**, and **labels used**: labelled events that
  an arm read for monitoring, comparison, or training.

All of them are reported for every arm. Intervals are 95% percentile intervals of the paired
difference between two arms. They resample blocks of 7 days within each month, the same days for
both arms, and the seeds. Months are not resampled: the result describes this stream and makes no
claim about other networks.

## Success criteria for 2011 to 2015

Both compare the recovery policy with monthly retraining that always deploys.

1. Quality: the lower bound is above -0.01 for ROC-AUC and above -0.03 for recall at the budget.
2. Fewer changes: at most half of the model changes of monthly retraining.

"Better" is claimed only when an interval lies above zero. An interval that includes zero and stays
above the lower bound of criterion 1 is reported as a tie. An interval below zero is reported as
worse, also when the loss is within that bound.

## Does the judgement help?

The recovery policy is compared with error-triggered retraining on four values: ROC-AUC and recall
at the budget, with the margins above, and the false alarms and recall as served, with intervals
only. The wait and the threshold reset are said to help if

- the policy is better on ROC-AUC or recall at the budget and worse on neither, or
- it ties on both and serves clearly fewer false alarms without clearly lower recall, or clearly
  higher recall without clearly more false alarms.

If none of the four values differs, the result is a tie and is reported as one, with the model
changes, trainings, and labels of both arms next to it. If the policy is worse on ROC-AUC or recall
at the budget, the judgement is reported as a loss. Fewer false alarms at lower recall, or the
reverse, is reported as a trade-off.

Two limits of this comparison:

- It cannot show the value of the explanation by traffic type, because no action depends on it.
  Whether the explanation names the right cause is measured on injected breaks (last section).
- The gate compares rankings, so a retrained model whose only advantage is a better threshold does
  not win a trial. Error-triggered retraining therefore cannot repair a threshold that has drifted.
  This is part of the difference that is measured.

The limits are tuned for the policy. The final run also reports error-triggered retraining for every
limit of the grid.

## Amendments

- 24 December 2026, before the tuning run: quarterly and error-triggered retraining and the
  comparison with the latter were added. The gated monthly arm now also brings a replaced model back
  if it wins, so that all arms with a ranking gate follow the rules of the policy.

## Later parts

Their details are added here before their first run.

- **Injected breaks.** A seeded script removes, adds, or shifts segments at random times in the
  tuning years, and leaves some periods without a break. Measured: how often the policy names the
  right segment, false alarms in the periods without a break, and detection delay.
- **Wikipedia edits.** The untouched test. The wiki is chosen by size and activity only. All
  settings are frozen before its data is scored, it runs once, and the result is reported either
  way.
