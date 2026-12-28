# Evaluation protocol for the unknown-attack detector (E9)

A classifier learns the attacks in its training data. E9 asks two questions about attacks of families
that were not in it:

1. Does a detector that has learned normal traffic only, running beside the classifier, find more of
   them than the classifier alone?
2. Are its reviews better spent than the same number of reviews on the events nearest the
   classifier's threshold?

This document fixes the data, arms, measures, and success criteria. `configs/eval/e9.yaml` and
`configs/novelty.yaml` hold the same values for the code. They are committed before the run and do not
change after it. If a criterion fails, the result is reported as it is.

## The test days had been seen

Thursday and Friday are not untouched data:

- They were scored while the first classifier was built. The analysis behind its number of trees used
  the recall per attack family on these days (DECISIONS D-019), and windows of both days decided how
  the data-quality checks work (D-022).
- The families, their number of flows, and their times are published with the dataset.

The detector was designed and set on Monday to Wednesday only. Nobody has run it, or any part of it,
on Thursday or Friday, and the script opens these days only after the detector has been chosen on the
others. So E9 shows how a detector that was not fitted to these attacks does on them. That is weaker
evidence than days that nobody had looked at.

## Data

CICIDS2017 in the improved release, one day per file.

| Day | Used for | Attack families |
|---|---|---|
| Monday | training | none |
| Tuesday | training, tuning | FTP-Patator, SSH-Patator |
| Wednesday | training, tuning | DoS Slowloris, Slowhttptest, Hulk, GoldenEye, Heartbleed |
| Thursday | test | web attacks (brute force, XSS, SQL injection), infiltration, port scan after it |
| Friday | test | botnet, port scan, DDoS |

No family of the test days occurs in training. Flows labelled "Attempted" had no effect on their
target and count as normal, as everywhere in this repository. They are listed separately, because a
reviewer may still want to see them.

The input is that of the live stack: 83 flow features and 7 features over the last 10 and 60 seconds.
The latter are computed without Redis, with exact counts where Redis estimates them.

## Classifier

It is built like the first model of the live stack: LightGBM with `configs/model.yaml` on Monday to
Wednesday. One block of ten minutes in five is held out, and the threshold lets 0.1% of the normal
events in these blocks raise an alarm.

## Detector

It learns from the normal events that teach the classifier and never sees an attack. It has two parts,
and an event is flagged when either part says so:

- **Unusual combination.** A second LightGBM model learns to tell normal events from mixed ones. A
  mixed event is a normal event that takes 5 to 50% of its columns from other normal events, so each
  value is ordinary and only the combination is not.
- **Extreme values.** For each column, a table holds the values that one in ten, one in a hundred, and
  so on up to one in 100,000 normal events exceed, with eight steps per power of ten. The score adds up
  the powers of ten that an event passes in its ten most extreme columns. The first part cannot see
  such values, because no mixed event contains them.

Each part gets half of the budget: together they may flag 0.1% of the normal events in the held-out
blocks. This is the false-alarm budget of the classifier on this source, and it is not tuned.

**Choice on the tuning days.** Two folds train on two days and test on the third, whose families are
then unknown: Monday and Tuesday for Wednesday, Monday and Wednesday for Tuesday. Four detectors are
compared: both parts, each part alone, and an isolation forest, the usual choice for this task. The
one that flags the largest share of the attack events at the budget wins, averaged over the seven
families and three seeds. If that is not the detector in use, the run stops before it opens the test
days.

The settings of the parts were found in the same way, by trying a few values on the same two folds.

## Arms

Only events that the classifier passes can go to review. At most 5% of the events of a day so far go
there, in the order of the stream. This is the cap of the segment hold (`configs/segment_hold.yaml`),
which both share in the live stack.

| Arm | Goes to review |
|---|---|
| Classifier alone | nothing |
| Detector | the events that it flags, while the cap allows |
| Nearest the threshold, same time | as many events as the detector sent in the same ten minutes |
| Nearest the threshold, spread evenly | as many events as the detector sent on that day, spread evenly over the day |

"Nearest" means the passed events with the highest classifier score. Both of these arms look at ten
minutes of traffic before they choose, which a live system could not do. The first one also learns
from the detector when there is something to review. The second one is what a team without a detector
could do.

The segment hold takes no part. It compares a day with the weeks before it, and this dataset has five
days.

## Measures

- **Share of unknown attacks found:** events of a family that raised an alarm or went to review. The
  main measure is the mean over the families of the test days, so that a scan with thousands of flows
  does not hide an attack with a dozen.
- **Time to the first find** of each family, from its first event.
- **Reviews:** how many, and how many of them show an attack, an attempted one, or other normal
  traffic.
- **Net benefit** per 1,000 events: missed attacks avoided, minus one for every 5 reviews, the price
  used in E7. Reviewers are assumed to be right.
- **Load without an attack:** false alarms and reviews in blocks of ten minutes that contain no attack
  and no attempted one.
- **Scoring latency** for 256 events, with and without the detector.

## Success criteria

The detector helps if all three hold:

1. **It finds more.** For the mean share found, the 95% interval of the difference to each of the two
   "nearest" arms lies above zero.
2. **It is not one attack.** The difference to each of them stays positive whichever single family is
   left out.
3. **Its reviews are worth their cost.** The 95% interval of the net benefit lies above zero.

If one of them fails, the result is reported and the detector is switched off in
`configs/novelty.yaml`.

The intervals resample the seeds (five, for the classifier and the detector together) and, within each
family, blocks of one minute, the same ones for every arm. For the net benefit they resample blocks of
ten minutes of both days. Families are not resampled: the result describes these attacks and makes no
claim about others.

## Sensitivity

Reported next to the result, without a part in the criteria:

- the classifier at 1% false alarms, where it finds more by itself,
- the detector at 0.05%, 0.2%, and 0.5% of normal events,
- a cap of 2% and of 10%,
- the other three detectors.

## Limitations

- Two days of one laboratory network, with one instance of each attack. How the detector does on other
  networks is not measured.
- When one attack sends thousands of events, the first ones use up the cap. An attack that follows on
  the same day then finds little room.
- A review is counted as if it were answered at once. Nothing here says how fast people work.
- The detector says that an event is unusual, not that it is an attack. New normal traffic is unusual
  too, until a model has learned from it.

## Amendments

None.

## Outcome

E9 ran once, on 25 December 2026 (`results/e9_unknown_attacks.json`, tables in `docs/results.md`).

1. **It finds more: failed.** The interval of the difference lies above zero against the reviews that
   are spread evenly, but not against those in the same minutes.
2. **It is not one attack: passed.**
3. **Its reviews are worth their cost: passed.**

So the detector is switched off (DECISIONS D-046). Its code and this result stay as an experiment.
These days have now judged the detector as well, so another version of it needs other data.

Reviews just below the threshold are in use instead (D-047). This protocol planned such reviews only as
comparisons for the detector and set no criterion for them, so E9 is no test of them. On Wikipedia edits
they are worth their cost ([E11](wikipedia-edits.md)), which says nothing about unknown attacks.
