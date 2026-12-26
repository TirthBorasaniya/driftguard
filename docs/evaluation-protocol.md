# Evaluation protocol for the retraining strategies (E6 to E8)

E6 and E7 answer three questions, each by comparing two arms that differ in one thing:

1. Does a policy that waits, resets the threshold, or retrains on evidence keep a model as good as
   monthly retraining does, with fewer model changes?
2. Does its judgement add anything to retraining as soon as labelled errors pass a limit?
3. Does sending one suspicious part of the traffic to review avoid enough wrong decisions during a
   break to be worth the reviews?

E8 tests the strategy that became the default after E6, on breaks that no earlier run has used. Its
questions and rules are in a section of their own.

This document fixes the settings, metrics, and success criteria. `configs/eval/e6.yaml`,
`configs/eval/e7.yaml`, and `configs/eval/e8.yaml` hold the same values for the code. The values of a
run are committed before it and do not change after it.

## Order of work

1. `make eval-e6-tune` replays 2006 to 2010 and the tuning scenarios of the injected breaks, chooses
   the recipe, the policy, and the segment hold, and writes `results/e6_tuning.json`.
2. `make eval-e7` tests that policy and hold on new scenarios and writes
   `results/e7_injected_breaks.json`. The chosen settings go into `configs/recovery_policy.yaml` and
   `configs/segment_hold.yaml`.
3. `make eval-e6` replays 2006 to 2015 once with these settings and writes
   `results/e6_recovery.json`. It refuses to start unless both results are committed and come from
   the current evaluation configs, both tuned configs hold the chosen settings, and tracked files
   have no uncommitted changes.

Steps 1 and 2 do not load events after 2010. If a criterion fails, the result is reported as it is.
The settings are not tuned again on later years.

4. `make eval-e8` tests the default strategy and writes `results/e8_default_strategy.json`.
5. `make eval-e8-diagnostic` replays 2011 to 2015 with the changes that followed E6 and writes
   `results/e8_diagnostic.json`. It is a diagnostic and never a headline.

Steps 4 and 5 refuse to start while tracked files have uncommitted changes. Steps 2 and 3 refuse to
run again with the present configs, because the recipe and the trial have changed since; their results
name the commits that made them.

## Data

Kyoto 2006+ (AnoShift subsets) in event-time order.

| Years | Use |
|---|---|
| 2006, 2007 | History: trains the model that serves first |
| 2008 to 2010 | Tuning: the recipe, the policy, the segment hold, and the monthly targets; days for E7 |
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
  and requires identical decisions, models, actions, and reviews before it.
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
| Recovery policy with segment hold | as the recovery policy | as the recovery policy |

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

## Segment hold

A part of the traffic is a segment within one of three score bands: passed clearly, passed narrowly,
or alarm. The hold sends one suspicious part to review and leaves the rest to the model.

- **Without labels.** A part surges when its share of the day and its number of events are several
  times the highest day of the 28 days before the model began to serve. If one segment accounts for
  most of the surge, 50 of its events are reviewed first. A segment that falls silent is named as a
  cause, but there is nothing to review.
- **With labels.** A part is held at once when recent labels show that it contains most of the wrong
  decisions and that more than 20% of the decisions there are wrong (lower 95% bound).
- **Uncertain.** If no segment accounts for enough of the surge or of the wrong decisions, nothing
  happens.
- **Release.** Each day the newest 100 verdicts decide, once there are 30: at 20% wrong or less, the
  part is released and its size counts as normal. A new model or threshold ends every hold.
- **Cap.** At any moment of a day at most 5% of its events so far have gone to review. Beyond the
  cap, the model's decision stands.

The hold never changes the model, the threshold, or the time of a retraining, so both arms of the
recovery policy serve identical models. Their difference is the effect of the hold alone.

Two assumptions favour the hold: reviewers are always right, and they answer by the next day. Their
verdicts are used only to continue or release a hold; training and monitoring do not see them
earlier than other labels.

## Settings

Fixed: a false-alarm budget of 1% of normal events, windows of at least 200 labelled events per
class, a maximum wait of 14 days, two refused models before a person is asked, 14 days of
probation, and the numbers in the section above.

| Tuned | Values |
|---|---|
| Training window | 30, 60, 90, 180, 365 days |
| Rows per class | 20,000, 60,000, 120,000 |
| Policy: false-alarm limit | 2%, 3%, 5% |
| Policy: accepted recall drop | 0.03, 0.05, 0.10 |
| Policy: days to confirm | 3, 7 |
| Hold: surge factor | 2, 5, 10, 20 |
| Hold: smallest share of a day | 2%, 5% |
| Hold: share one segment must account for | 50%, 70%, 90% |

**Recipe** (training window and rows per class): the highest mean monthly ROC-AUC of *monthly*
retraining on 2008 to 2010. It is chosen for the baseline, not for the policy.

**Policy:**

1. Keep the settings that meet both success criteria (see below) on 2008 to 2010.
2. Of these, keep the ones that reset the threshold or retrain no more often on quiet days than the
   earlier choice does on the same scenarios.
3. Take the one that acts fastest on the harmful breaks: the mean number of days until the first
   useful action, where a break without one within 30 days counts as 30.

If no setting passes step 2, the quietest one that passed step 1 is taken. If none passes step 1,
the one with the highest ROC-AUC is taken. Either case is reported.

Steps 2 and 3 use the tuning scenarios of the injected breaks. The earlier choice (a false-alarm
limit of 2%, a recall drop of 0.20, and 7 days to confirm) came from a rule that took the fewest
model changes among settings of equal quality. The years 2008 to 2010 have no large break, so that
rule rewarded a policy that does nothing.

**Hold:** the settings that name the fewest causes on quiet days among those within 5% of the
highest net benefit, summed over the tuning scenarios and 2008 to 2010.

**Net benefit** of the hold: wrong decisions that reviews avoided, minus the reviews at 5 reviews
per wrong decision, per 1,000 events.

The final run also reports every setting of the policy on the report years, with one seed, to show
how much the result depends on them.

## Injected breaks (E7)

A scenario takes 105 consecutive days of 2008 to 2010, puts them in random order, trains the first
model on 30 of them, and serves the other 75. Shuffled days keep their variation but have no trend,
so the only lasting change is the injected one. No day is used twice.

The break falls at a random moment between the 25th and the 41st served day:

- **Remove:** a segment with at least 10% of the events falls silent.
- **Add:** normal events of a segment that was rarer than 1%, or of an unknown service, appear. They
  make up 10% to 50% of the later traffic and look like known normal traffic or like known attacks.
- **Shift:** in a segment with at least 10% of the events, 30% to 100% of the normal events start to
  look like attacks, or of the attacks like normal events.
- **None:** no change.

The policy and the hold are tuned on 160 scenarios (40 without a break, 20 remove, 40 add, 60 shift)
and tested on 440 others (80, 60, 100, 200), drawn with other seeds. A break is harmful when it
raises the errors per event of the first model, left alone, by half. This does not depend on the
policy, so every policy is judged on the same breaks. Measured on the test scenarios:

- **Speed:** mean days to the first useful action on harmful breaks, counted as above.
- **Failure to act:** how often nothing happens within 30 days when attacks start to look like
  normal traffic: no threshold reset, retraining, or hold, and no useful action. Reported for the
  earlier choice, for the policy, and for the policy with the hold.
- **Correct cause named:** the first clear explanation within 30 days of the break names the changed
  segment. Reported for the explanation without labels, for holds that labels started, for the
  policy when it resets the threshold or retrains, and for whichever comes first.
- **False alarms:** causes named, threshold resets, retrainings, and holds that were not useful (see
  below), per 100 days without a break.
- **Detection delay:** days from the break to the first correct cause.
- Errors, reviews, and the first useful action after the break, with and without the hold.

As a baseline, the same number of reviews is spent evenly on the events nearest to the threshold.

## E8: the default strategy on unused breaks

After the final run of E6, retraining on labelled errors with a segment hold became the default, and
two causes of the failure of August 2014 were removed: the recipe holds out one hour in five instead
of one day in five, and a trial also compares the decisions of both models at their own thresholds
(DECISIONS D-036 to D-038). The default was chosen after looking at the results of E6, so E6 is no
evidence for it.

E8 builds 440 scenarios exactly as E7 does (80 without a break, 60 remove, 100 add, 200 shift), with
seeds that neither the tuning nor E7 used. The rule of the trial and the length of the held-out
blocks were chosen on the tuning scenarios and on 2008 to 2010, with August 2014 in view.

| Arm | Strategy | Difference from the default |
|---|---|---|
| Default | error-triggered | |
| Recovery policy | recovery policy | waits, resets the threshold, asks a person |
| Default before the fix | error-triggered | whole days held out, trials compare the ranking only |

Every arm runs alone and with the segment hold beside it. Arms are compared on the same scenarios and
both either with or without the hold.

- **Main measure:** wrong decisions, false alarms and missed attacks together, per 1,000 events in
  the 30 days after a break, over all breaks and per kind.
- **Verdict:** `fewer` or `more` when the 95% interval of the paired difference over scenarios
  excludes zero, otherwise `no clear difference`.
- **Fix:** it is kept unless the default makes clearly more wrong decisions than before the fix over
  all breaks. The breaks here bring no traffic that fills a single day, so no gain is expected.
- **Hold:** it helps if the lower bound of its net benefit is above zero, as in E7.
- **Recovery policy:** the difference is reported next to what the policy saves: trainings, model
  changes, and labels.
- Also reported: days to the first useful action, retrainings on quiet days, named causes, the
  sensitivity checks of E7, and what the holds that started without labels contributed.

The diagnostic replays the stream of E6 with three seeds for monthly retraining and for both
strategies with and without the hold. Its breaks are counted from the first day of the changed
traffic, 1 June 2013 and 23 August 2014; the second date was found after the final run.

## Metrics

Monthly values are averaged with equal weight per month.

- **ROC-AUC** of the served scores. Scores of different models are not comparable, so events are
  grouped by the model that served them, and groups are weighted by their pairs. Groups with fewer
  than 100 events of a class are left out, and the share left out is recorded.
- **Recall at the budget**: recall with the threshold set so that 1% of the same month's normal
  events alarm.
- **False alarms and recall as served**: the share of normal events that raised an alarm at the
  threshold in use, their number, and the share of attacks caught. Only these two show the effect of
  a threshold reset or a hold, because ROC-AUC and recall at the budget depend on neither. A
  reviewed event is neither a false alarm nor missed.
- **AUPRC** only next to the attack share, because it depends on it.
- **Months below target**: below the median month of monthly retraining in the tuning years minus
  0.05 (ROC-AUC) or 0.15 (recall at the budget).
- **Model changes**, **trainings**, **threshold resets**, **labels used** (labelled events that an
  arm read for monitoring, comparison, or training), and **review load** (events sent to review).

Around each break, for every arm:

- **False alarms, missed attacks, and review load** in the first 30 days.
- **Time to the first useful action.** A new model or threshold is useful when, over the next 7
  days, it makes at least 10% fewer wrong decisions than the replaced one would have made. A hold is
  useful when more than 20% of its reviews find a wrong decision.
- **Recovery time**: days until ROC-AUC over the next 7 days is at the target.

A break is the first day of a listed month on which the mix of normal traffic over the next 3 days
has made half of that month's largest change against the 28 days before. The months are April and
November 2009 (tuning) and June 2013 and August 2014 (report).

All of them are reported for every arm. Intervals are 95% percentile intervals of the paired
difference between two arms. They resample blocks of 7 days within each month, the same days for
both arms, and the seeds. Months are not resampled: the result describes this stream and makes no
claim about other networks. For the hold's net benefit, scenarios or blocks of 7 days are resampled.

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

- The explanation by traffic type decides only about the segment hold, which is compared separately.
- The gate compares rankings, so a retrained model whose only advantage is a better threshold does
  not win a trial. Error-triggered retraining therefore cannot repair a threshold that has drifted.
  This is part of the difference that is measured.

The limits are tuned for the policy. The final run also reports error-triggered retraining for every
limit of the grid.

## Does the segment hold help?

It helps if its net benefit is above zero, with the lower bound of the interval above zero, both on
the test scenarios and on 2008 to 2010. The same is reported for 2011 to 2015 in the final run. If
it does not help, that is reported and the policy without the hold is kept.

The price of 5 reviews per wrong decision is a judgement. The share of reviews that avoid a wrong
decision is reported, so that another price can be applied: when 60% of the reviews do, the hold
pays off as soon as a wrong decision is worth more than 1 / 0.6 = 1.7 reviews. False alarms and
missed attacks are listed separately, because a team that looks at every alarm anyway gains nothing
when alarms go to review.

Sensitivity, on the same data and with the same settings. For each case it is stated whether the
hold still helps:

- Reviewers who are wrong about 10% of the events. A wrong answer is a wrong decision, also where
  the model had been right.
- Answers that take 3 days instead of one.
- Both together.
- A wrong decision that is worth 2, 5, 10, or 20 reviews, for each of these kinds of reviewers.

## Limitations

- Without labels, the hold sees only traffic that is new or grows fast. It cannot see a change
  inside a large segment, for example attacks that start to look like the normal traffic of that
  segment. Such a change is found only when labels arrive.
- The injected breaks change one thing at a time, and their kinds and sizes are choices.
- Tuning and test scenarios are different draws from the same days of 2008 to 2010. The test shows
  how the settings handle new breaks, not new traffic.
- No setting that met the success criteria was as quiet as the earlier choice, so step 2 of the rule
  for the policy could not be met. The setting in use, the quietest of them, resets the threshold or
  retrains between two and three times as often on quiet days.
- The training recipe in use is the largest of the grid. Windows of 180 and 365 days are about
  equally good, but 120,000 rows per class are better than 60,000, so more rows might help further.
  Monthly retraining and the policy share the recipe.
- The report years had been seen, and all results come from one data source.
- Found after the final run: the break date of August 2014 lies before the change of traffic that
  makes the models fail. The recovery time of 0 days for that break does not describe the recovery,
  and its first 30 days cover only part of the failure.
- Found after E8: the expectation that the fix changes nothing on injected breaks was wrong. Normal
  traffic that takes on the features of attacks also led to models that miss most attacks at their
  own threshold, so the fix lowers the missed attacks there.

## Amendments

- 24 December 2026, before the tuning run: quarterly and error-triggered retraining and the
  comparison with the latter were added. The gated monthly arm now also brings a replaced model back
  if it wins, so that all arms with a ranking gate follow the rules of the policy.
- 24 December 2026, after the first tuning run and before the final run:
  - The segment hold, its arm, the injected breaks (E7), and the measures around a break were added.
  - The first tuning run had chosen the setting with the fewest model changes, which rewarded
    inaction. The rule now asks for the fastest setting that is no less quiet. A recall drop of 0.20
    was removed from the grid, and 0.03 was added.
  - That run had chosen the largest training window and row limit of the grid. 365 days and 120,000
    rows were added.
  - The sensitivity checks for the hold were added.

- 25 December 2026, after the final run: E8 and its diagnostic were added. The recipe and the trial
  changed as described there, so E6 and E7 describe the versions before that.

## Later parts

- **Wikipedia edits.** The untouched test of the default strategy. The wiki is chosen by size and
  activity only. All settings are frozen before its data is scored, it runs once, and the result is
  reported either way. The details are added here before the run.
