# Evaluation protocol for questions about groups of events (E10)

A reviewer who answers once for a group of near-identical events saves work, and a wrong group spoils
decisions. E10 asks:

1. Which way to group needs the fewest answers without deciding events wrongly?
2. If the daily limit counts questions instead of events, how much of an unknown attack is found, and
   for how many answers?

It also stores the comparison behind the limit from which events go to review (DECISIONS D-047).

This document fixes the data, the ways to group, the measures, and the rules that follow from the
result. `configs/eval/e10.yaml` and `configs/data/cicids2017.yaml` hold the same values for the code.
They are committed before the run and do not change after it.

## This is not a test

E10 uses Monday to Wednesday of CICIDS2017 only, and the script refuses the other two days. The
grouping rule and its values were found by trying a few on these three days, so the result shows how
the rule does where it was made. The untouched test is [E11](wikipedia-edits.md), on Wikipedia edits.

## Data and models

Each day is reviewed by a model that was trained on the other two, so that its attacks are unknown.
Monday has no attack and shows the work of a quiet day. Tuesday has two attack families and Wednesday
five.

The model is that of the live stack: LightGBM with `configs/model.yaml`, one block of ten minutes in
five held out. On the normal events of these blocks at most 0.1% raise an alarm and at most 1% reach
the review limit. Five seeds.

The events in review are those that raise no alarm and reach the review limit. The segment hold takes
no part, because it compares a day with the weeks before it.

## Reviewers

A group asks when it starts, and again each time it has grown tenfold since its last question. A pause
of 60 minutes ends it. The reviewer answers at once and is right about the event with which the group
asks. The answer counts for every event up to the next question. An event is decided wrongly if its own
label differs. Attacks without an effect on their target ("Attempted") count as normal, as everywhere
in this repository.

## Ways to group

Near-identical events always have the reason, the model, its decision, and the traffic type in common.
The ways differ in what comes on top:

| Way | In common |
|---|---|
| Every event alone | nothing; every event asks for itself |
| Same score | the exact score |
| Same addresses | source and destination address |
| Same sizes | duration, and packets and bytes in both directions, each within the same range |
| Sizes and addresses | both |

A range spans a factor of 4.

**Choice.** Without a limit on questions, a way is admissible if a shared answer decides at most 0.1%
of the events in review wrongly, over all days and seeds. Among the admissible ways the one with the
fewest questions is chosen. The live stack uses "Same sizes". If another way is chosen, the live stack
changes to it, and if only "Every event alone" is admissible, it goes back to that.

## The limit

A day begins with room for 50 questions, and its events bring more: one per 500, per 1,000, or per
2,000 events. The chosen way is played with each of these limits and compared with the classifier alone
and with the limit before: every event asks for itself, and at most 5% of the events of the day so far
are in review. A question without room is asked as soon as there is some, and the events until then
stay with the model.

The limit of one question per 1,000 events stays if both hold:

1. **Fewer answers.** On each of the three days it needs fewer answers than the limit in events.
2. **It finds no less.** The 95% interval of the difference in the mean share found does not lie below
   zero.

If one of them fails, the live stack returns to the limit in events.

## Measures

- **Questions** per day: the answers that a day needs.
- **Decided wrongly:** share of the events in review whose label differs from the shared answer, and how
  many of them are attacks.
- **Share of an unknown attack found:** events of a family that raise an alarm or that a reviewer calls
  an attack; the mean over the seven families.
- **Net benefit** per 1,000 events: missed attacks avoided, minus normal events that an answer calls an
  attack, minus one for every 5 questions, the price used in E7.

## Sensitivity

Reported next to the result, without a part in the choice:

- reviewers whose answer is wrong 10% of the time, at random per question,
- other values of the rule, one at a time: a range factor of 2 and 16, a pause of 10 minutes and of a
  whole day, and asking again at a hundredfold growth or never.

## The review limit

Five widths of the band below the threshold are compared, from 0.3% to 5% of the normal events. Every
event asks for itself, at most 5% of a day. Each width is compared with as many reviews nearest the
threshold spread evenly over the day, the arm of E9 that needs no detector. The highest scores of the
last ten minutes are a third way that a live system could use. The width in use was chosen for its net
benefit on these days before this script existed; if the run shows another order, D-047 says so.

## Intervals

They resample the seeds and blocks of time, the same ones for every way: blocks of ten minutes within a
day for questions, wrong decisions, and net benefit, and blocks of one minute within a family for the
share found.

## Limitations

- One laboratory network. Its attack tools send thousands of nearly equal flows, which favours groups.
- Reviewers are right about what they see and answer at once. A slower one leaves more events waiting,
  but does not change how many questions there are.
- Nobody has measured how long an answer takes.

## Amendments

None.
