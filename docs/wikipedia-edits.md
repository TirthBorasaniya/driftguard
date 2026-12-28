# Evaluation protocol for edits of Greek Wikipedia (E11)

All earlier experiments use network traffic that had been looked at while the strategies were designed. E11
asks whether the same settings work on a source on which nobody had tried anything: edits of a Wikipedia,
where a bad edit is one that somebody reverts.

This document fixes the data, the labels, the inputs, the strategies, and the success criteria.
`configs/data/wikipedia.yaml` and `configs/eval/e11.yaml` hold the same values for the code. All of them are
committed before the file with the edits is downloaded. The test years are opened once, and the result is
reported whatever it is.

## Which wiki

Greek Wikipedia, chosen by size and activity only. The rule: of the Wikipedias whose whole history is at
most 1 GB to download, the one with the most edits by people in its quietest month of 2020, the last year
before the test. The quietest month counts, because every month has to be judged.

| Wikipedia | Download | Quietest month of 2020 |
|---|---|---|
| Greek | 976 MB | 29,446 edits |
| Bengali | 732 MB | 26,785 |
| Egyptian Arabic | 859 MB | 21,470 |
| Simple English | 1,001 MB, over the limit | 19,056 |

34 wikis were compared, by the file sizes of the
[MediaWiki History dump](https://dumps.wikimedia.org/other/mediawiki_history/readme.html) of November 2026 and
by Wikimedia's public counts of edits to articles by registered and unregistered people. No figure about
reverts was read. By the sum of the year Egyptian Arabic would lead, but 73% of its edits fall into five
months.

## Years

| Period | Use |
|---|---|
| 2019, 2020 | Teach the first model of the test, and serve for a rehearsal |
| January 2021 to October 2026 | Test |

The test ends in October 2026, so that it includes about a year after most wikis replaced the IP addresses of
people without an account by temporary accounts, in autumn 2025. No model that was trained before knows such
authors.

The dump is one file with all years. The reader drops every line outside of the period it is asked for as
soon as it knows its time, and counts nothing about it. In the rehearsal this period ends with 2020, so the
last edits of that year, whose labels would arrive in 2021, have none.

## Edits and labels

The events are edits by people to existing articles. Left out are bots, first versions of a page, and pages
outside of the articles. An edit by a bot is one whose author was marked as a bot at that time.

An edit is **bad** if somebody else has reverted it and the revert still stands 48 hours after the edit. A
[revert](https://meta.wikimedia.org/wiki/Research:Revert) brings a page back to exactly an earlier version.
In detail:

- 48 hours is a common cutoff in Wikimedia's research.
- An author who takes back their own edit has corrected it, so the edit is not bad.
- If a revert is undone and the edit reverted once more, the last of these steps within the 48 hours counts.
- Every label arrives 48 hours after its edit, also that of a normal edit. So quick reverts get no head start.
- An edit on a page that is deleted within these 48 hours has no label and is left out.

**What was hidden or deleted later.** The dump describes every edit as of November 2026, and it says less about
some edits than was known at the time. A model could learn from such a gap what happened later. So these edits
are left out, and the results file counts them:

- Administrators have hidden the author, the comment, or the text. The dump then marks the author as somebody
  without an account.
- The page has been deleted since. The dump then has no comment, and for some pages no age.
- Somebody whose name was hidden later has reverted the edit. It may have been the author.

**Bots and people.** Some reverts come from bots. The strategies learn from both kinds. The main result counts
only edits that a person reverted, and edits that a bot reverted are left out of it. These have a table of
their own, if a month has at least 100 of them.

## Inputs

18 facts about the author, the page, and the edit, as they were at the moment of the edit. No text is read.

| About | Inputs |
|---|---|
| Author | kind (IP address, temporary, new, or older account), age, earlier edits, time since the last edit, number of user groups |
| Page | age, earlier edits, time since the last edit |
| Edit | size of the page after it, bytes added, bytes removed, minor or not, length of the comment, whether it brings back an earlier version, desktop or mobile, source or visual editor, hour, weekday |

An account is new with fewer than 10 edits or within its first 4 days, the usual limits of Wikimedia's wikis.
Everything that says what happened later stays out, for example the tag `mw-reverted` and the groups that an
author has today. Of the tags only those are read that the software sets when an edit is saved.

A traffic type is the kind of author together with desktop or mobile.

`tests/unit/test_wikipedia.py` builds pairs of wikis that share a past and differ in everything after it, and
requires the same inputs and labels for the past. `tests/unit/test_wikipedia_eval.py` does the same with every
strategy. Names, IP addresses, and comments are read to compute these numbers and are not stored.

## What is frozen

The strategies, their limits and trials, the training recipe, the segment hold, and the model are those of the
live stack: `configs/recovery_policy.yaml`, `configs/segment_hold.yaml`, `configs/model.yaml`, and
`configs/retrain.yaml`. An alarm is raised for at most 1% of the normal edits. Labels, inputs, and traffic types
are new for this source. They follow from Wikimedia's documentation, and none of them was chosen by its effect
on a score.

Five seeds set the seed of LightGBM and the sample of labels that a strategy reads. The labels themselves are
the same for every seed.

## Strategies

Those of E6: no retraining, retraining every month with and without a trial, every quarter, on labelled errors,
on drift signals, and the recovery policy, and the last two label-driven ones also with the segment hold.
Retraining on labelled errors with the segment hold is the default.

## Success criteria

"Clearly" means that the whole 95% interval lies on that side. Recall is measured at 1% false alarms.

1. **Does retraining on labelled errors keep the model good?** This is the main result. It passes if both
   hold:
   - It keeps up with retraining every month: the loss is clearly smaller than 0.01 in ROC-AUC and than 0.03 in
     recall.
   - It beats no retraining: in one of the two the gain is clearly larger than the same margin, and in neither
     the loss is.

   Against no retraining only a difference counts that is clearly larger than its margin. With this many edits
   a difference can be clear and still be far too small to matter. If the strategy keeps up and is not worse than
   no retraining by that much, and if neither it nor retraining every month is better by that much, nothing broke
   on this wiki, and the question is **not decided**.
2. **Is the segment hold worth its reviews?** Its net benefit is clearly above zero, at the price of 5 reviews
   per wrong decision of E7 and E8.
3. **Are reviews just below the threshold worth theirs?** The same for the default strategy with the thresholds of
   CICIDS2017, an alarm at 0.1% and a review from 1% of the normal edits. Every edit asks for itself, up to 5%
   of the edits of a day (DECISIONS D-047).
4. **Does one answer for near-identical edits hold?** On these reviews, without a limit on questions, a shared
   answer decides at most 0.1% of the edits wrongly, as in E10. Near-identical edits have the same traffic type
   and model, and the bytes added, the bytes removed, and the earlier edits of the author each lie within the
   same range (DECISIONS D-048).

Questions 2 to 4 count both kinds of reverts. What fails there is not recommended for such a source.

## Measures

ROC-AUC, recall at 1% false alarms, and the decisions as served are those of
[E6](evaluation-protocol.md#metrics): monthly values with equal weight, grouped by the model that served. The
intervals resample blocks of 7 days within each month, the same days for both strategies, and the seeds. For
reviews they resample blocks of 7 days. Reviewers are right and answer by the next day; the same sensitivity
checks as in E7 are reported.

Reported next to the criteria: every other strategy, trainings, model changes, labels used, each year, and
every action of the default strategy.

## Wikimedia's own model

Wikimedia has a [revert-risk model](https://meta.wikimedia.org/wiki/Machine_learning_models/Production/Language-agnostic_revert_risk)
for all Wikipedias. Its public service scores one edit per request. It learned from edits of 2022, so the
comparison begins in January 2023. From every month 400 edits that people reverted and 400 others are drawn at
random, and both models are measured on them.

There is no criterion for this comparison, for two reasons. The model reads what an edit changed, and
DriftGuard's does not. And the service looks up how many edits an author has made until today, so on an old edit
it knows a part of the future. The last 12 months are therefore reported apart as well.

The script asks for at most 5 edits a second, one after the other, a third of what Wikimedia allows without a
login, and names this repository as its contact.

## Order of work

1. This protocol, the configs, and the code are committed. Until then the code has only met made-up wikis.
2. `make download-wikipedia` fetches the dump and records its checksum.
3. `make eval-e11-rehearsal` teaches a first model with 2019, serves 2020 with every strategy, and writes
   `e11_rehearsal.json`. It shows whether the code works on real edits and whether there are enough bad ones
   for the test to answer its questions. Its numbers are no result.
4. The test runs once, from January 2021 on. The script refuses to start if the code or a config has changed
   since the committed rehearsal, or if a result exists.

## Result

The years from January 2021 on were opened once, on 28 December 2026, with the code and the settings of the
rehearsal below. The main question is not decided, questions 2 and 3 pass, and question 4 fails. On the sample
from 2023 on DriftGuard ranks edits better than Wikimedia's own model.
[results.md](results.md#e11-edits-of-greek-wikipedia) has the tables and what they mean.

## Rehearsal

A model of 2019 served 2020 with every strategy. These numbers are no result. They show that the evaluation runs
on real edits, and what the test will be able to say.

- **Bad edits.** There are far more than the strategies need.
- **Question 1.** The intervals are several times narrower than the margins, so the test can tell whether
  retraining on labelled errors keeps up with retraining every month. Whether it beats no retraining depends on
  the test years: in 2020 nothing broke, and the first model stayed as good as the others, so the question is
  not decided there.
- **Questions 2 and 3.** One year is enough to tell reviews that are worth their price from others.
- **Question 4.** Edits are not copies of each other, so a shared answer is often wrong. The test will hardly say
  anything else.
- **Bots** revert almost nothing here, so there will be no table for them.

<!-- results:e11_rehearsal:start -->
**Rehearsal, not a result.** It tries the evaluation on years that are not the test. 414,231 edits from 2020-01-01 until before 2021-01-01, mean over 5 seeds. People reverted 34,409 of them (8.3%), and bots 21. In 14 days there were at least 980 bad edits, and a trial of a new model needs 200.

| Question | Answer | Numbers |
|---|---|---|
| 1. Does retraining on labelled errors keep the model good? | not decided | Against every month: ROC-AUC +0.0001 [-0.0028, +0.0020], recall -0.0030 [-0.0086, +0.0036]. Against never: ROC-AUC +0.0031 [+0.0003, +0.0050], recall -0.0073 [-0.0125, -0.0011] |
| 2. Is the segment hold worth its reviews? | passed | +0.26 [+0.10, +0.46] wrong decisions avoided per 1,000 edits, net of the reviews, 28% of the reviews found a wrong decision |
| 3. Are reviews just below the threshold worth theirs? | passed | +8.68 [+7.94, +9.46] wrong decisions avoided per 1,000 edits, net of the reviews, 55% of the reviews found a wrong decision |
| 4. Does one answer for near-identical edits hold? | failed | 6.07% of 11,580 edits decided wrongly, with 8,882 answers |

Every strategy, measured on the edits that people reverted, as means over months:

| Strategy | ROC-AUC | Recall at 1% false alarms | Normal edits with an alarm | Bad edits caught | Model changes / trainings | Labels used / reviews |
|---|---|---|---|---|---|---|
| Never retrain | 0.893 | 0.213 | 1.61% | 25.9% | 0.0 / 0.0 | 0 / 0 |
| Monthly, always deploy | 0.896 | 0.209 | 1.42% | 23.9% | 11.0 / 11.0 | 379,854 / 0 |
| Monthly, ranking gate | 0.895 | 0.204 | 1.54% | 24.1% | 8.8 / 11.0 | 389,174 / 0 |
| Quarterly, ranking gate | 0.891 | 0.196 | 1.80% | 24.8% | 2.0 / 3.0 | 317,611 / 0 |
| Error-triggered, ranking gate | 0.896 | 0.206 | 1.46% | 24.0% | 7.6 / 9.8 | 384,634 / 0 |
| Error-triggered with segment hold | 0.896 | 0.206 | 1.46% | 25.2% | 7.6 / 9.8 | 384,634 / 1,460 |
| Drift signals, PR-AUC gate | 0.890 | 0.198 | 28.46% | 90.6% | 1.4 / 3.0 | 410,923 / 0 |
| Recovery policy | 0.894 | 0.205 | 1.61% | 24.8% | 3.8 / 5.4 | 330,092 / 0 |
| Recovery policy with segment hold | 0.894 | 0.205 | 1.61% | 25.2% | 3.8 / 5.4 | 330,092 / 517 |

|  | ROC-AUC | Recall at 1% false alarms | False alarms served | Recall served |
|---|---|---|---|---|
| Error-triggered minus never retrain | +0.0031 [+0.0003, +0.0050], better | -0.0073 [-0.0125, -0.0011], worse, within margin | -0.0015 [-0.0021, -0.0008], lower | -0.0190 [-0.0241, -0.0138], lower |
| Error-triggered minus monthly, always deploy | +0.0001 [-0.0028, +0.0020], tie | -0.0030 [-0.0086, +0.0036], tie | +0.0004 [-0.0003, +0.0012], no clear difference | +0.0017 [-0.0024, +0.0063], no clear difference |
| Error-triggered minus monthly, ranking gate | +0.0011 [-0.0021, +0.0041], tie | +0.0020 [-0.0027, +0.0070], tie | -0.0008 [-0.0017, +0.0002], no clear difference | -0.0007 [-0.0070, +0.0052], no clear difference |
| Error-triggered minus quarterly, ranking gate | +0.0046 [+0.0021, +0.0063], better | +0.0097 [+0.0047, +0.0157], better | -0.0033 [-0.0048, -0.0019], lower | -0.0073 [-0.0113, -0.0028], lower |
| Error-triggered minus drift signals, PR-AUC gate | +0.0057 [+0.0014, +0.0092], better | +0.0082 [+0.0028, +0.0138], better | -0.2700 [-0.2794, -0.2621], lower | -0.6658 [-0.6786, -0.6550], lower |
| Error-triggered minus recovery policy | +0.0024 [+0.0010, +0.0038], better | +0.0010 [-0.0015, +0.0054], tie | -0.0014 [-0.0030, -0.0004], lower | -0.0078 [-0.0174, -0.0011], lower |

|  | ROC-AUC 2020 | Recall 2020 |
|---|---|---|
| Never retrain | 0.893 | 0.213 |
| Monthly, always deploy | 0.896 | 0.209 |
| Monthly, ranking gate | 0.895 | 0.204 |
| Quarterly, ranking gate | 0.891 | 0.196 |
| Error-triggered, ranking gate | 0.896 | 0.206 |
| Drift signals, PR-AUC gate | 0.890 | 0.198 |
| Recovery policy | 0.894 | 0.205 |

The segment hold beside retraining on labelled errors:

|  | Events reviewed | Reviews that avoided a wrong decision | Wrong decisions avoided | Net wrong decisions avoided per 1,000 events |
|---|---|---|---|---|
| Hold, at most 2% reviewed, 2020 | 0.31% | 28% | 1.2% | +0.26 [+0.14, +0.41] |
| Hold, at most 5% reviewed, 2020 | 0.35% | 28% | 1.3% | +0.26 [+0.10, +0.46] |
| Hold, at most 10% reviewed, 2020 | 0.27% | 26% | 0.9% | +0.17 [+0.02, +0.39] |
| Same reviews nearest the threshold, 2020 | 0.35% | 49% | 2.3% | +1.01 [+0.96, +1.06] |

Is the net benefit clearly above zero with other reviewers and other prices?

|  | Worth 2 reviews | Worth 5 reviews | Worth 10 reviews | Worth 20 reviews |
|---|---|---|---|---|
| Reviewers right, next day | no (-0.8) | yes (+0.3) | yes (+0.6) | yes (+0.8) |
| Reviewers 10% wrong, next day | no (-2.0) | no (-0.2) | yes (+0.5) | yes (+0.8) |
| Reviewers right, after 3 days | no (-1.0) | yes (+0.3) | yes (+0.7) | yes (+1.0) |
| Reviewers 10% wrong, after 3 days | no (-1.9) | no (-0.2) | yes (+0.4) | yes (+0.6) |

| Traffic type | Share of the edits | Bad |
|---|---|---|
| older/desktop | 60.2% | 1.7% |
| ip/desktop | 15.7% | 18.2% |
| older/mobile | 10.4% | 3.2% |
| ip/mobile | 9.6% | 34.0% |
| new/desktop | 2.9% | 15.6% |
| new/mobile | 1.3% | 30.9% |

Left out of 1,248,850 revisions since 2019-01-01: outside of the articles: 207,822; by a bot: 168,894; first version of a page: 49,924; author, comment, or text hidden later: 525; after the period, or no label yet: 1,871; page deleted before the label: 10,233; page deleted later: 24,145.

_Source: `results/e11_rehearsal.json`, run `2026-12-28T18-01-32Z_e11_rehearsal`, git `77b29e5`, hardware: Apple M4, 10 logical CPUs, 16 GB._
<!-- results:e11_rehearsal:end -->

Wikimedia's own model on a small sample of the same year, to try the comparison:

<!-- results:e11_revert_risk_rehearsal:start -->
The same 599 edits for both models, 299 of them reverted by people; 1 more had no score. Wikimedia's model reads what an edit changed, and it knows what the author has done until today.

|  | DriftGuard | Wikimedia's model | Difference |
|---|---|---|---|
| All 12 months, ROC-AUC | 0.887 | 0.850 | +0.032 [+0.004, +0.055] |
| All 12 months, recall | 0.367 | 0.266 | +0.092 [+0.018, +0.193] |
| Newest 12 months, ROC-AUC | 0.887 | 0.850 | +0.032 [+0.004, +0.055] |
| Newest 12 months, recall | 0.367 | 0.266 | +0.092 [+0.018, +0.193] |

_Source: `results/e11_revert_risk_rehearsal.json`, run `2026-12-28T04-44-47Z_e11_revert_risk_rehearsal`, git `dc2ba01`, hardware: Apple M4, 10 logical CPUs, 16 GB._
<!-- results:e11_revert_risk_rehearsal:end -->

## Limitations

- A revert is a judgement of whoever happened to look. Some follow from a dispute, and some bad edits stay.
- A partial revert, which removes an edit but not everything after it, is not seen.
- One wiki. Its vandals, bots, and patrollers are not those of another one.
- Where Wikimedia lists the switch to temporary accounts, it does not name the day for Greek.
- The thresholds of question 3 were chosen for traffic with 300,000 normal events a day. Here one false alarm in
  a thousand edits is about one a day.

## Amendments

- 27 December 2026, after a first look at the edits of 2019 and 2020 and before any score was read: edits on
  pages that have been deleted since are left out. The first version kept those that were deleted later than 48
  hours after the edit. The dump turned out to have no comment for any of them and no age of the page for a tenth
  of them, so two inputs would have told the model about the future.
- 28 December 2026, after the first rehearsal and before the test years were opened: against no retraining only
  differences that are clearly larger than the margins count. The first version counted every clear difference.
  In 2020 a recall that was 0.007 lower than without retraining would have decided the question, although 0.03
  counts as keeping up. The change makes it harder to pass.
