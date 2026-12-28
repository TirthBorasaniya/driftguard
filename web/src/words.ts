import type { Verdict } from "./api";
import type { GroupDetail, RuleCondition, RuleInput, RuleVersion } from "./api-types";
import { events, featureName, featureValue, percent } from "./format";

/** An answer that was given since the page was opened. */
export interface Answered {
  id: string;
  segment: string;
  verdict: Verdict;
  decided: number;
}

export const ANSWERS: Record<Verdict, string> = {
  attack: "Attack",
  normal: "Normal",
  unsure: "Not sure",
};

/** Each answer with the key that gives it. */
export const KEYS: [string, Verdict][] = [
  ["a", "attack"],
  ["n", "normal"],
  ["s", "unsure"],
];

// the reasons of `own_reason`, of the segment hold, and of the rules in the consumer
export const REASONS: Record<string, string> = {
  "rules disagree": "Two rules disagree",
  "sample of a rule": "Sample of what a rule calls normal",
  "near the threshold": "Just below the threshold",
  "held part": "Part of the traffic that is held",
  "unusual combination": "Unusual combination of values",
  "extreme values": "Extreme values",
};

export const EXAMPLES: Record<string, string> = {
  newest: "Newest",
  first: "First",
  "most different": "Most different",
};

const TIMES: Record<number, string> = { 10: "tenfold", 100: "a hundredfold" };

/** What an answer did, for the line above the questions. */
export function done({ segment, verdict, decided }: Answered): string {
  const those = `${events(decided)} of ${segment}`;
  const [are, stay] = decided === 1 ? ["is", "stays"] : ["are", "stay"];
  return verdict === "unsure"
    ? `Not sure: ${those} ${stay} with the model.`
    : `${ANSWERS[verdict]}: ${those} ${are} decided.`;
}

/** Which events an answer decides. */
export function reach({ waiting, asks_again_at }: GroupDetail): string {
  const those = waiting === 1 ? "this event" : `the ${events(waiting)} that wait`;
  if (asks_again_at === null) {
    return `Decides ${those}.`;
  }
  const growth = TIMES[asks_again_at] ?? `by a factor of ${asks_again_at}`;
  return `Decides ${those} and later ones like ${waiting === 1 ? "it" : "them"}, until the group has grown ${growth}.`;
}

// what the strategy and the segment hold do, by the kind of the action
export const ACTIONS: Record<string, string> = {
  wait: "Waiting for more labels",
  burst: "A short excursion has ended",
  recalibrate: "The alarm has a new threshold",
  retrain: "A new model is trained",
  promote: "A new model serves",
  refuse: "A new model was refused",
  roll_back: "The model before serves again",
  escalate: "A person has to decide",
  hold: "Held",
  confirm: "Hold confirmed for",
  release: "Released",
  replaced_by_operator: "Somebody has replaced the model",
  rule_ended: "A rule has ended",
};

// ----- rules -----

export const TESTS: Record<RuleCondition["test"], string> = {
  "=": "is",
  "<": "below",
  "<=": "at most",
  ">": "above",
  ">=": "at least",
};

export const STATES: Record<RuleVersion["state"], string> = {
  draft: "Draft",
  silent: "Silent",
  live: "Live",
  ended: "Ended",
};

// what happens to a rule, by the kind of the change
export const CHANGES: Record<string, string> = {
  written: "Written",
  silent: "Checked silently",
  live: "Decides",
  asked: "Asked for",
  renewed: "Goes on for longer",
  ended: "Ended",
};

/** Where a version stands. */
export const standing = ({ state, share }: Pick<RuleVersion, "state" | "share">) =>
  state === "live" ? `Live, ${percent(share)} of its hits` : STATES[state];

/** A value as a person reads it: its name, such as `tcp`, or the number with its unit. */
export function valueText(inputs: RuleInput[], name: string, value: number): string {
  const named = inputs.find((input) => input.name === name)?.named ?? {};
  const known = Object.entries(named).find(([, other]) => other === value);
  return known ? known[0] : featureValue(name, value);
}

/** What a rule checks, as a sentence without an end. */
export const checks = (conditions: RuleCondition[], inputs: RuleInput[]) =>
  conditions
    .map(({ input, test, value }, position) => {
      const name = featureName(input);
      const start = position === 0 ? name : name.charAt(0).toLowerCase() + name.slice(1);
      return `${start} ${TESTS[test]} ${valueText(inputs, input, value)}`;
    })
    .join(" and ");

/** The version of a rule that matters most: the newest on live traffic, or else the newest. */
export const present = <T extends RuleVersion>(versions: T[]): T | undefined =>
  versions.findLast(({ state }) => state === "live") ??
  versions.findLast(({ state }) => state === "silent") ??
  versions.at(-1);
