import type { Verdict } from "./api";
import type { GroupDetail } from "./api-types";
import { events } from "./format";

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

// the reasons of `own_reason` and of the segment hold in the consumer
export const REASONS: Record<string, string> = {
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
};
