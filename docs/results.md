# Results

Every run writes one JSON file to `results/` with the git commit, a hash of its config, the package
versions, and the hardware. `make results` fills the tables in this document and in the README from
these files, and CI fails if a table and its file differ. An experiment without a committed results file
has an empty place here, and the README quotes nothing from it.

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

## The untouched test

### E11 Edits of Greek Wikipedia

Do the same strategies work on a source on which nobody had tried anything? The settings of the live
stack meet edits of Greek Wikipedia from January 2021 to October 2026. An edit is bad if somebody else
has reverted it and the revert still stands 48 hours after the edit. The model sees 18 facts about the
author, the page, and the edit, and no text. `docs/wikipedia-edits.md` fixes the data, the four
questions, and their criteria. It was amended twice while only 2019 and 2020 were open. The later years
were opened once, on 28 December 2026.

**Retraining on labelled errors: not decided.** The default keeps up with retraining every month. It
ranks 0.0025 lower, which is clear and far within the margin of 0.01, and it finds as many bad edits at
1% false alarms. But it does not beat the model that is never retrained by more than the margins, and
retraining every month does not either. That model knows only 2019 and 2020 and still reaches a ROC-AUC
of 0.927 in 2026, against 0.928 for both others. So the default does no harm on a source that hardly
changes, and its 74 trainings and 37 model changes were not needed there. What it is worth after a break
this test cannot say. The recovery policy trained 14 times and ranks 0.0019 below the default.

**Segment hold: passed, by little.** Its net benefit is above zero, but it reviews only 0.13% of the
edits and avoids 0.6% of the wrong decisions. The same number of reviews nearest the threshold avoids
more. On Kyoto it was the other way round (E6, E8). If reviewers are wrong about one edit in ten, the
hold is no longer worth the price of 5 reviews per wrong decision.

**Reviews just below the threshold: passed.** 51% of them find a wrong decision. They avoid 20% of all
wrong decisions for 25 reviews a day.

**One answer for near-identical edits: failed.** A shared answer decides 4.73% of the edits wrongly, and
0.1% is allowed. It would also save only 20% of the answers. The rehearsal had shown the same. Edits are
not copies of each other, as the flows of a flood or a scan are. The rule is on for CICIDS2017 only, and
it is not recommended for a source like this one.

Three more observations. The protocol has no criterion for them:

- The strategies raise more alarms than their budget of 1% of the normal edits: 1.31% with the default,
  1.43% without retraining, and 1.08% with monthly retraining.
- From October 2025 to January 2026 monthly retraining without a trial catches only 1% to 3% of the bad
  edits. On 10 September 2025 the wiki had replaced IP addresses by temporary accounts. The thresholds of
  the models trained after that are far too high: at most 0.04% of the normal edits raise an alarm. The
  default catches 14% to 20% in these months, because its trial compares the decisions at the thresholds
  in use (D-037). In the run whose actions are stored it refused all ten candidates of that time, nine of
  them for more wrong decisions. The model that is never retrained catches 15% to 28%. A trial is all
  that separates the two monthly strategies: over 2025 the one with it catches 21.6%, the one without it
  17.7%.
- Retraining on drift signals raises an alarm on 25% of the normal edits. This strategy sets its
  threshold to catch 95% of the bad edits that it holds out, and it has no limit on false alarms. The
  Kubernetes chart runs it.

`make download-wikipedia` fetches the dump, `make eval-e11-rehearsal` repeats the rehearsal, and
`make eval-e11 ARGS=--o-open-the-test-years` repeats the test at the commit named below. It refuses to
run while a result exists.

<!-- results:e11_wikipedia:start -->
**Test on years that nobody had looked at, run once.** 2,266,880 edits from 2021-01-01 until before 2026-11-01, mean over 5 seeds. People reverted 140,939 of them (6.2%), and bots 82. In 14 days there were at least 275 bad edits, and a trial of a new model needs 200.

| Question | Answer | Numbers |
|---|---|---|
| 1. Does retraining on labelled errors keep the model good? | not decided | Against every month: ROC-AUC -0.0025 [-0.0036, -0.0017], recall -0.0008 [-0.0043, +0.0023]. Against never: ROC-AUC +0.0024 [+0.0013, +0.0033], recall +0.0025 [-0.0013, +0.0063] |
| 2. Is the segment hold worth its reviews? | passed | +0.08 [+0.02, +0.16] wrong decisions avoided per 1,000 edits, net of the reviews, 27% of the reviews found a wrong decision |
| 3. Are reviews just below the threshold worth theirs? | passed | +7.11 [+6.61, +7.56] wrong decisions avoided per 1,000 edits, net of the reviews, 51% of the reviews found a wrong decision |
| 4. Does one answer for near-identical edits hold? | failed | 4.73% of 56,922 edits decided wrongly, with 45,615 answers |

Every strategy, measured on the edits that people reverted, as means over months:

| Strategy | ROC-AUC | Recall at 1% false alarms | Normal edits with an alarm | Bad edits caught | Model changes / trainings | Labels used / reviews |
|---|---|---|---|---|---|---|
| Never retrain | 0.905 | 0.208 | 1.43% | 25.4% | 0.0 / 0.0 | 0 / 0 |
| Monthly, always deploy | 0.910 | 0.212 | 1.08% | 21.3% | 69.0 / 69.0 | 2,239,607 / 0 |
| Monthly, ranking gate | 0.907 | 0.209 | 1.34% | 24.4% | 32.4 / 69.0 | 2,252,371 / 0 |
| Quarterly, ranking gate | 0.905 | 0.205 | 1.33% | 23.7% | 8.2 / 23.0 | 2,249,416 / 0 |
| Error-triggered, ranking gate | 0.908 | 0.211 | 1.31% | 24.2% | 37.0 / 74.2 | 2,185,643 / 0 |
| Error-triggered with segment hold | 0.908 | 0.211 | 1.30% | 24.6% | 37.0 / 74.2 | 2,185,643 / 2,859 |
| Drift signals, PR-AUC gate | 0.901 | 0.198 | 24.93% | 89.8% | 4.0 / 17.0 | 2,264,523 / 0 |
| Recovery policy | 0.906 | 0.208 | 1.40% | 25.0% | 8.8 / 14.0 | 1,521,199 / 0 |
| Recovery policy with segment hold | 0.906 | 0.208 | 1.35% | 25.2% | 8.8 / 14.0 | 1,521,199 / 3,557 |

|  | ROC-AUC | Recall at 1% false alarms | False alarms served | Recall served |
|---|---|---|---|---|
| Error-triggered minus never retrain | +0.0024 [+0.0013, +0.0033], better | +0.0025 [-0.0013, +0.0063], tie | -0.0013 [-0.0019, -0.0008], lower | -0.0128 [-0.0185, -0.0078], lower |
| Error-triggered minus monthly, always deploy | -0.0025 [-0.0036, -0.0017], worse, within margin | -0.0008 [-0.0043, +0.0023], tie | +0.0023 [+0.0019, +0.0028], higher | +0.0285 [+0.0251, +0.0321], higher |
| Error-triggered minus monthly, ranking gate | +0.0005 [-0.0009, +0.0016], tie | +0.0014 [-0.0014, +0.0043], tie | -0.0003 [-0.0009, +0.0004], no clear difference | -0.0020 [-0.0077, +0.0046], no clear difference |
| Error-triggered minus quarterly, ranking gate | +0.0024 [+0.0012, +0.0034], better | +0.0058 [+0.0022, +0.0087], better | -0.0003 [-0.0007, +0.0002], no clear difference | +0.0044 [+0.0005, +0.0076], higher |
| Error-triggered minus drift signals, PR-AUC gate | +0.0064 [+0.0052, +0.0074], better | +0.0124 [+0.0088, +0.0159], better | -0.2363 [-0.2497, -0.2278], lower | -0.6561 [-0.6650, -0.6484], lower |
| Error-triggered minus recovery policy | +0.0019 [+0.0007, +0.0030], better | +0.0023 [-0.0015, +0.0062], tie | -0.0009 [-0.0018, -0.0001], lower | -0.0083 [-0.0171, +0.0004], no clear difference |

|  | ROC-AUC 2021 | ROC-AUC 2022 | ROC-AUC 2023 | ROC-AUC 2024 | ROC-AUC 2025 | ROC-AUC 2026 | Recall 2021 | Recall 2022 | Recall 2023 | Recall 2024 | Recall 2025 | Recall 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Never retrain | 0.905 | 0.902 | 0.893 | 0.908 | 0.900 | 0.927 | 0.197 | 0.217 | 0.184 | 0.215 | 0.207 | 0.234 |
| Monthly, always deploy | 0.905 | 0.906 | 0.898 | 0.916 | 0.909 | 0.928 | 0.201 | 0.217 | 0.189 | 0.208 | 0.208 | 0.254 |
| Monthly, ranking gate | 0.905 | 0.904 | 0.896 | 0.910 | 0.905 | 0.927 | 0.196 | 0.216 | 0.187 | 0.212 | 0.207 | 0.244 |
| Quarterly, ranking gate | 0.905 | 0.903 | 0.895 | 0.906 | 0.902 | 0.925 | 0.197 | 0.215 | 0.183 | 0.215 | 0.199 | 0.224 |
| Error-triggered, ranking gate | 0.905 | 0.904 | 0.896 | 0.912 | 0.904 | 0.928 | 0.199 | 0.214 | 0.190 | 0.210 | 0.207 | 0.252 |
| Drift signals, PR-AUC gate | 0.902 | 0.898 | 0.891 | 0.905 | 0.894 | 0.922 | 0.196 | 0.209 | 0.182 | 0.195 | 0.195 | 0.217 |
| Recovery policy | 0.905 | 0.902 | 0.894 | 0.908 | 0.903 | 0.926 | 0.197 | 0.217 | 0.185 | 0.213 | 0.207 | 0.238 |

The segment hold beside retraining on labelled errors:

|  | Events reviewed | Reviews that avoided a wrong decision | Wrong decisions avoided | Net wrong decisions avoided per 1,000 events |
|---|---|---|---|---|
| Hold, at most 2% reviewed, 2021 to 2026 | 0.13% | 27% | 0.6% | +0.09 [+0.05, +0.14] |
| Hold, at most 5% reviewed, 2021 to 2026 | 0.13% | 27% | 0.6% | +0.08 [+0.02, +0.16] |
| Hold, at most 10% reviewed, 2021 to 2026 | 0.19% | 27% | 0.9% | +0.13 [+0.03, +0.25] |
| Same reviews nearest the threshold, 2021 to 2026 | 0.13% | 48% | 1.0% | +0.36 [+0.35, +0.37] |

Is the net benefit clearly above zero with other reviewers and other prices?

|  | Worth 2 reviews | Worth 5 reviews | Worth 10 reviews | Worth 20 reviews |
|---|---|---|---|---|
| Reviewers right, next day | no (-0.3) | yes (+0.1) | yes (+0.2) | yes (+0.3) |
| Reviewers 10% wrong, next day | no (-1.3) | no (-0.1) | yes (+0.3) | yes (+0.5) |
| Reviewers right, after 3 days | no (-0.5) | yes (+0.1) | yes (+0.3) | yes (+0.4) |
| Reviewers 10% wrong, after 3 days | no (-1.4) | no (-0.2) | yes (+0.2) | yes (+0.4) |

| Traffic type | Share of the edits | Bad |
|---|---|---|
| older/desktop | 65.4% | 1.2% |
| older/mobile | 11.6% | 2.5% |
| ip/desktop | 8.9% | 19.2% |
| ip/mobile | 7.8% | 31.2% |
| new/desktop | 2.8% | 11.4% |
| temporary/mobile | 1.3% | 20.9% |
| temporary/desktop | 1.3% | 14.4% |
| new/mobile | 1.0% | 27.6% |

Left out of 4,548,901 revisions since 2019-01-01: outside of the articles: 737,033; by a bot: 460,408; first version of a page: 194,793; author, comment, or text hidden later: 5,980; after the period, or no label yet: 2,280; page deleted before the label: 35,935; page deleted later: 58,401; name of the one who reverted hidden later: 1.

_Source: `results/e11_wikipedia.json`, run `2026-12-28T18-43-19Z_e11_wikipedia`, git `55dba1f`, hardware: Apple M4, 10 logical CPUs, 16 GB._
<!-- results:e11_wikipedia:end -->

#### Wikimedia's own model

Wikimedia's
[revert-risk model](https://meta.wikimedia.org/wiki/Machine_learning_models/Production/Language-agnostic_revert_risk)
is one model for all Wikipedias and learned from edits of 2022. Both models are measured on the same
edits, 400 that people reverted and 400 others from every month since January 2023. The protocol sets no
criterion for this comparison. `make eval-e11` also asks for these scores, which takes at least two
hours. The service answers with what it knows today, so a repeated run gives slightly different numbers.

DriftGuard ranks these edits better, and it finds more of the bad ones at 1% false alarms. The lead is at
least as large in the newest 12 months, where the service knows the least of an author's future. This
does not show a better method:

- DriftGuard learned from this wiki, with the definition of a bad edit on which both are measured.
  Wikimedia's model works on every wiki without that.
- Retraining explains little of the lead. Over the same months, on all edits, the model that was never
  retrained ranks only 0.003 below the default.
- DriftGuard is measured for each model that served in a month, as in E6, and so on smaller groups of
  edits. There the recall at 1% false alarms comes out slightly too high, which favours DriftGuard. Edits
  of a model that served fewer than 100 good or bad ones in a month are left out.

<!-- results:e11_revert_risk:start -->
The same 36,734 edits for both models, 18,371 of them reverted by people; 66 more had no score. Wikimedia's model reads what an edit changed, and it knows what the author has done until today.

|  | DriftGuard | Wikimedia's model | Difference |
|---|---|---|---|
| All 46 months, ROC-AUC | 0.908 | 0.881 | +0.027 [+0.024, +0.030] |
| All 46 months, recall | 0.224 | 0.158 | +0.067 [+0.049, +0.089] |
| Newest 12 months, ROC-AUC | 0.920 | 0.892 | +0.028 [+0.021, +0.035] |
| Newest 12 months, recall | 0.274 | 0.161 | +0.113 [+0.079, +0.160] |

_Source: `results/e11_revert_risk.json`, run `2026-12-28T21-04-48Z_e11_revert_risk`, git `2c9c1e0`, hardware: Apple M4, 10 logical CPUs, 16 GB._
<!-- results:e11_revert_risk:end -->

## Retraining strategies and the segment hold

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

#### What the recovery policy saves and costs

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
the default was chosen on them. The untouched test is E11. Reproduce with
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

## Reviews of single events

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
reviews, not a test of them. On Wikipedia edits they are worth their cost (E11).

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
on these days, so this is not a test. In the untouched test it fails (E11). The rules for the choice are
fixed in `docs/review-groups.md`.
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

## Experiments without committed results

These experiments belong to the first version of the system. They have scripts and configs, and none of
them has a committed results file, so nothing is claimed from them. The first version reported 98% precision
at 99% recall; no run or split reproduces that figure, and it is not used.

### E1 Model quality (CICIDS2017)

Time-ordered results lead: the model trains on Monday to Wednesday and is tested on Thursday and
Friday, whose attack families never appear in training. A within-day split is a secondary view and
a random stratified split is an upper-bound reference only. Ablations drop `dst_port`, vary the
`attempted_policy` (default `benign`: rows labeled "Attempted" count as benign), and compare
CICFlowMeter features with and without the behavioral features. Reproduce with `make eval-e1`.
The tree count (100) comes from a validation-only rule, but the analysis behind it used per-family recall
on the test days, so the test numbers of E1 would not be fully independent (D-019).

<!-- results:e1_model_quality:start -->
<!-- results:e1_model_quality:end -->

### E2 Drift detection benchmark

Shifts are injected into stationary base segments at a known onset; every detector and the
combined policy are scored on detection delay, false alarms, and misses. ADWIN depends on delayed
labels, so results are reported at label coverage 1.0 and 0.3. E2 runs offline on shuffled base segments
with event-count windows for both datasets; live Kyoto monitoring uses calendar months. Reproduce with
`make benchmark-drift`.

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
