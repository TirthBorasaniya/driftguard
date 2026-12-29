/**
 * Everything that the demo shows. It is made up: a small office network on a morning in December.
 * Many hosts send requests that the model just lets pass, and new badge readers raise false alarms.
 */
import type {
  Action,
  Answer,
  GroupDetail,
  MeasuredVersion,
  RuleChange,
  RuleCondition,
  RuleCount,
  RuleDetail,
  RuleExample,
  RuleOptions,
  RuleRecord,
  SignedIn,
  Status,
} from "../src/api-types";

/** A time in UTC, such as `at("12-10 09:41")`. */
const at = (time: string) => Date.parse(`2026-${time.replace(" ", "T")}Z`);
const today = (clock: string) => at(`12-10 ${clock}`);

export const DATASET = "demo";
const TODAY = today("00:00");
const NEWEST = today("09:41");

export const VISITOR: SignedIn = { name: "visitor", role: "viewer", expires_at: 0 };

const MODEL = {
  version: "7",
  since_ms: at("11-24 00:00"),
  threshold: 0.412,
  review_threshold: 0.236,
  recall: 0.94,
};

// what a reviewer sees of an event, and the middle 90% of the normal traffic
const USUAL = {
  flow_duration: [250, 6.2e7],
  total_fwd_packet: [1, 28],
  total_bwd_packets: [1, 35],
  total_length_of_fwd_packet: [34, 4800],
  total_length_of_bwd_packet: [60, 38_000],
  dst_port: [53, 51_000],
  src_conn_count_60s: [1, 46],
  src_unique_dst_ports_60s: [1, 5],
  src_unique_dst_hosts_60s: [1, 14],
} as const;
const INPUTS = Object.keys(USUAL) as (keyof typeof USUAL)[];

// ----- what the system did -----

const BADGES = "udp/1024-49152";
const HELD = `${BADGES}, alarm`;

const ACTIONS: Action[] = [
  { at_ms: at("12-09 00:00"), kind: "hold", reason: "surge", evidence: { part: HELD } },
  {
    at_ms: TODAY,
    kind: "retrain",
    reason:
      `false alarms went from 1.2% to 5.6%; ${BADGES} accounts for 4 of 4 points ` +
      "(share 1% to 5%, rate 2% to 90%)",
    evidence: {},
  },
  {
    at_ms: TODAY,
    kind: "confirm",
    reason: "the verdicts show that the model is wrong here",
    evidence: { part: HELD },
  },
];

// ----- questions -----

type Seen = [clock: string, score: number, source: string, destination: string, values: number[]];

interface Sketch {
  id: string;
  reason: string;
  segment: string;
  /** When the group asked, and how many events each question covers. */
  asked: [clock: string, events: number][];
  answers?: {
    question: number;
    verdict: Answer["verdict"];
    reviewer: string;
    clock: string;
    seen: number;
  }[];
  sources: number;
  destinations: number;
  /** The newest event, the first one, and the most different one, with values as in `USUAL`. */
  events: Seen[];
}

const SHOWN = ["newest", "first", "most different"];

/** Twelve digits that stand for a host, like the salted keys that the service shows. */
function keyOf(host: string): string {
  let hash = 0xcbf29ce484222325n;
  // what comes after the name spreads a difference in it over all digits
  for (const byte of new TextEncoder().encode(`${host} in the demo`)) {
    hash = BigInt.asUintN(64, (hash ^ BigInt(byte)) * 0x100000001b3n);
  }
  return hash.toString(16).padStart(16, "0").slice(0, 12);
}

/** A group with everything that follows from its questions, its answers, and its examples. */
function group({
  id,
  reason,
  segment,
  asked,
  answers = [],
  events,
  ...hosts
}: Sketch): GroupDetail {
  const questions = asked.map(([clock, covered], i) => ({
    number: i + 1,
    asked_ms: today(clock),
    events: covered,
  }));
  const after = (question: number) =>
    questions.slice(question).reduce((sum, one) => sum + one.events, 0);
  const examples = events.map(([clock, score, source, destination, values], i) => ({
    event_id: `${id}-${i + 1}`,
    event_time: today(clock),
    score,
    why: SHOWN[i] ?? "",
    values: Object.fromEntries(INPUTS.map((name, column) => [name, values[column] ?? 0])),
    hosts: { source: keyOf(source), destination: keyOf(destination) },
  }));
  const scores = examples.map(({ score }) => score);
  const times = examples.map(({ event_time }) => event_time);
  return {
    id,
    reason,
    segment,
    model_version: MODEL.version,
    model_decision: Math.min(...scores) < MODEL.threshold ? "normal" : "attack",
    threshold: MODEL.threshold,
    review_threshold: MODEL.review_threshold,
    low_score: Math.min(...scores),
    high_score: Math.max(...scores),
    first_ms: Math.min(...times),
    last_ms: Math.max(...times),
    events: after(0),
    waiting: after(answers.at(-1)?.question ?? 0),
    question: questions.length,
    newest_event: `${id}-1`,
    common: INPUTS.map((name) => {
      const values = examples.map((example) => example.values[name] ?? 0);
      const [usual_low, usual_high] = USUAL[name];
      return { name, low: Math.min(...values), high: Math.max(...values), usual_low, usual_high };
    }),
    hosts: { source: hosts.sources, destination: hosts.destinations },
    asks_again_at: 10,
    questions,
    answers: answers.map(({ clock, ...given }, i) => ({
      ...given,
      number: i + 1,
      answered_at: today(clock),
    })),
    examples,
    // those of the day, and older ones about this traffic
    actions: ACTIONS.filter(
      ({ at_ms, evidence }) => at_ms >= TODAY || String(evidence.part).startsWith(`${segment}, `),
    ),
  };
}

export const GROUPS: GroupDetail[] = [
  group({
    id: "requests",
    reason: "near the threshold",
    segment: "tcp/<1024",
    asked: [
      ["03:27", 10],
      ["03:30", 90],
      ["03:33", 900],
      ["04:03", 201],
    ],
    answers: [{ question: 1, verdict: "attack", reviewer: "ana", clock: "03:29", seen: 7 }],
    sources: 20,
    destinations: 1,
    events: [
      ["04:09", 0.305, "outside 1", "web server", [1.21e6, 8, 9, 612, 41, 443, 1, 1, 1]],
      ["03:27", 0.303, "outside 2", "web server", [1.18e6, 8, 9, 604, 43, 443, 1, 1, 1]],
      ["03:58", 0.309, "outside 3", "web server", [1.34e6, 8, 9, 655, 41, 443, 2, 1, 1]],
    ],
  }),
  group({
    id: "names",
    reason: "near the threshold",
    segment: "udp/<1024",
    asked: [
      ["05:48", 10],
      ["06:11", 4],
    ],
    sources: 1,
    destinations: 1,
    events: [
      ["06:25", 0.352, "desk 14", "name server", [4.4e4, 2, 2, 371, 498, 53, 287, 1, 1]],
      ["05:48", 0.347, "desk 14", "name server", [3.8e4, 2, 2, 322, 452, 53, 214, 1, 1]],
      ["06:02", 0.349, "desk 14", "name server", [6.1e4, 2, 2, 336, 470, 53, 251, 1, 1]],
    ],
  }),
  group({
    id: "badges",
    reason: "held part",
    segment: BADGES,
    asked: [
      ["06:52", 10],
      ["07:10", 90],
      ["07:58", 164],
    ],
    answers: [
      { question: 1, verdict: "normal", reviewer: "ana", clock: "07:02", seen: 5 },
      { question: 2, verdict: "normal", reviewer: "ben", clock: "07:31", seen: 48 },
    ],
    sources: 12,
    destinations: 1,
    events: [
      ["09:40", 0.594, "badge reader 3", "door server", [420, 2, 1, 156, 48, 4070, 3, 1, 1]],
      ["06:52", 0.583, "badge reader 1", "door server", [390, 2, 1, 148, 44, 4070, 1, 1, 1]],
      ["08:21", 0.611, "badge reader 8", "door server", [470, 2, 1, 164, 52, 4070, 6, 1, 1]],
    ],
  }),
  group({
    id: "desktop",
    reason: "near the threshold",
    segment: "tcp/1024-49152",
    asked: [["07:18", 1]],
    sources: 1,
    destinations: 1,
    events: [
      [
        "07:18",
        0.364,
        "outside 4",
        "desk 7",
        [1.16e8, 1204, 1380, 96_500, 1_720_300, 3389, 2, 1, 1],
      ],
    ],
  }),
  group({
    id: "copies",
    reason: "rules disagree",
    segment: "tcp/1024-49152",
    asked: [["08:14", 3]],
    sources: 1,
    destinations: 1,
    events: [
      [
        "08:58",
        0.193,
        "file server",
        "backup server",
        [1.12e8, 1_286_340, 642_870, 1_770_402_816, 30_024_672, 9103, 1, 1, 1],
      ],
      [
        "08:14",
        0.188,
        "file server",
        "backup server",
        [1.03e8, 1_104_820, 551_200, 1_520_435_200, 26_118_240, 9103, 1, 1, 1],
      ],
      [
        "08:35",
        0.195,
        "file server",
        "backup server",
        [1.18e8, 1_390_114, 694_800, 1_912_602_624, 32_240_116, 9103, 1, 1, 1],
      ],
    ],
  }),
  group({
    id: "sample",
    reason: "sample of a rule",
    segment: "tcp/1024-49152",
    asked: [["09:05", 1]],
    sources: 1,
    destinations: 1,
    events: [
      [
        "09:05",
        0.531,
        "mail server",
        "backup server",
        [5.4e7, 448_310, 224_100, 642_318_336, 11_652_308, 9103, 1, 1, 1],
      ],
    ],
  }),
  group({
    id: "ping",
    reason: "near the threshold",
    segment: "icmp/<1024",
    asked: [["09:36", 4]],
    sources: 1,
    destinations: 4,
    events: [
      ["09:40", 0.274, "desk 22", "desk 1", [1.3e4, 2, 2, 128, 128, 0, 31, 1, 31]],
      ["09:36", 0.268, "desk 22", "desk 2", [1.0e4, 2, 2, 128, 128, 0, 24, 1, 24]],
      ["09:38", 0.271, "desk 22", "desk 3", [1.6e4, 2, 2, 128, 128, 0, 28, 1, 28]],
    ],
  }),
];

export const STATUS: Status = {
  dataset: DATASET,
  strategy: "error_triggered",
  newest_event_ms: NEWEST,
  judged_ms: TODAY,
  model: MODEL,
  trial: { version: "8", kind: "trial", since_ms: TODAY },
  held: [{ part: HELD, since_ms: at("12-09 00:00"), reason: "surge", confirmed: true }],
  errors: {
    false_alarms: { value: 0.056, low: 0.039, high: 0.08, n: 500, limit: 0.03 },
    missed: { value: 0.028, low: 0.017, high: 0.046, n: 500, limit: 0.055 },
  },
  drift: [
    {
      window_id: "window-1",
      detected_at: at("12-08 14:20"),
      severity: "HIGH",
      signals: { psi_max: 0.31 },
    },
  ],
  questions: { waiting: GROUPS.length, asked: 31, room: 23 },
};

// ----- rules -----

type Hits = [right: number, wrong: number, unknown: number];
/** A day: its events, the hits with and without another decision of the model, and what is left. */
type Met = [day: string, events: number, changed: Hits, same: Hits, left: number];

const hits = ([right, wrong, unknown]: Hits): RuleCount => ({
  hits: right + wrong + unknown,
  right,
  wrong,
  unknown,
});
const both = (one: RuleCount, other: RuleCount): RuleCount => ({
  hits: one.hits + other.hits,
  right: one.right + other.right,
  wrong: one.wrong + other.wrong,
  unknown: one.unknown + other.unknown,
});

/** What a rule has met since it is checked on live traffic; the total is that of the days. */
function record(since: string, met: Met[], examples: RuleExample[] = []): RuleRecord {
  const days = met.map(([day, events, changed, same, left]) => ({
    day_ms: at(`${day} 00:00`),
    events,
    changed: hits(changed),
    same: hits(same),
    left,
  }));
  const total = days.reduce((sum, day) => ({
    day_ms: sum.day_ms,
    events: sum.events + day.events,
    changed: both(sum.changed, day.changed),
    same: both(sum.same, day.same),
    left: sum.left + day.left,
  }));
  return { first_ms: at(since), end_ms: NEWEST + 1, total, days, examples };
}

const when = (input: string, test: RuleCondition["test"], value: number): RuleCondition => ({
  input,
  test,
  value,
});

type Written = "version" | "name" | "conditions" | "decision" | "written_ms";

const version = (
  own: Pick<MeasuredVersion, Written> & Partial<MeasuredVersion>,
): MeasuredVersion => ({
  state: "draft",
  share: 0,
  since_ms: null,
  until_ms: null,
  record: null,
  missing: [],
  asked: null,
  ...own,
});

const change = (
  number: number,
  kind: string,
  time: string,
  person: string | null,
  more: Partial<RuleChange> = {},
): RuleChange => ({
  version: number,
  kind,
  person,
  share: null,
  reason: null,
  changed_at: at(time),
  event_ms: at(time),
  ...more,
});

/** A copy to the backup server that a rule took for an attack. */
const copy = (
  time: string,
  score: number,
  duration: number,
  packets: [out: number, back: number],
  bytes: [out: number, back: number],
): RuleExample => ({
  event_id: `copy ${time}`,
  event_time: at(time),
  score,
  model_decision: score < MODEL.threshold ? "normal" : "attack",
  truth: "normal",
  values: {
    dst_port: 9103,
    flow_duration: duration,
    total_fwd_packet: packets[0],
    total_bwd_packets: packets[1],
    total_length_of_fwd_packet: bytes[0],
    total_length_of_bwd_packet: bytes[1],
  },
});

// the newest of the flows in which a program looks for printers, and which a rule took for attacks
const SCANS = Array.from(
  { length: 10 },
  (_, i): RuleExample => ({
    event_id: `scan-${i + 1}`,
    event_time: at("11-26 16:40") - i * 180_000,
    score: 0.158 + (i % 4) * 0.007,
    model_decision: "normal",
    truth: "normal",
    values: {
      dst_port: 9100,
      flow_duration: 1900 + i * 130,
      total_fwd_packet: 3,
      total_bwd_packets: 2,
      total_length_of_fwd_packet: 96,
      total_length_of_bwd_packet: 74,
      src_unique_dst_hosts_60s: 38 - i,
    },
  }),
);

const BACKUP = { name: "Copies to the backup server", decision: "normal" } as const;
const MUCH = { name: "Much data leaves at once", decision: "attack" } as const;

export const RULES: RuleDetail[] = [
  {
    rule: 1,
    versions: [
      version({
        ...BACKUP,
        version: 1,
        conditions: [when("dst_port", "=", 9103)],
        written_ms: at("11-23 08:40"),
        state: "ended",
        since_ms: at("11-23 08:41"),
        until_ms: at("12-02 09:12"),
      }),
      version({
        ...BACKUP,
        version: 2,
        conditions: [when("protocol", "=", 6), when("dst_port", "=", 9103)],
        written_ms: at("12-02 09:11"),
        state: "live",
        share: 0.5,
        since_ms: at("12-02 09:12"),
        until_ms: at("12-23 10:05"),
        record: record("12-02 09:12", [
          ["12-02", 7710, [14, 0, 0], [31, 0, 0], 74],
          ["12-03", 12_310, [22, 0, 0], [52, 0, 0], 118],
          ["12-04", 12_080, [19, 0, 0], [47, 0, 0], 104],
          ["12-05", 6420, [6, 0, 0], [12, 0, 0], 52],
          ["12-06", 5890, [5, 0, 0], [11, 0, 0], 47],
          ["12-07", 12_450, [21, 0, 0], [50, 0, 0], 121],
          ["12-08", 12_940, [24, 0, 0], [55, 0, 0], 816],
          ["12-09", 13_020, [18, 0, 3], [41, 0, 9], 783],
          ["12-10", 4118, [2, 0, 6], [5, 0, 16], 103],
        ]),
      }),
    ],
    changes: [
      change(1, "written", "11-23 08:40", "ana"),
      change(1, "silent", "11-23 08:41", "ana"),
      change(2, "written", "12-02 09:11", "ana"),
      change(1, "ended", "12-02 09:12", null, { reason: "version 2 has taken its place" }),
      change(2, "silent", "12-02 09:12", "ana"),
      change(2, "live", "12-07 08:31", "ana", { share: 0.1 }),
      change(2, "asked", "12-09 09:50", "ana", { share: 0.5 }),
      change(2, "live", "12-09 10:05", "ben", { share: 0.5, reason: "asked by ana" }),
    ],
  },
  {
    rule: 2,
    versions: [
      version({
        version: 1,
        name: "Many hosts in a minute",
        conditions: [when("src_unique_dst_hosts_60s", ">", 25)],
        decision: "attack",
        written_ms: at("11-18 10:20"),
        state: "ended",
        since_ms: at("11-18 10:21"),
        until_ms: at("11-27 00:00"),
        record: record(
          "11-18 10:21",
          [
            ["11-18", 6840, [3, 1, 0], [7, 0, 0], 4],
            ["11-19", 12_270, [4, 0, 0], [10, 0, 0], 6],
            ["11-20", 12_150, [5, 1, 0], [11, 0, 0], 5],
            ["11-21", 6310, [1, 0, 0], [4, 0, 0], 2],
            ["11-22", 5960, [1, 0, 0], [3, 0, 0], 1],
            ["11-23", 12_480, [6, 3, 0], [17, 0, 0], 7],
            ["11-24", 12_390, [5, 9, 0], [22, 0, 0], 6],
            ["11-25", 12_610, [6, 14, 0], [26, 1, 0], 4],
            ["11-26", 12_520, [5, 19, 0], [30, 0, 0], 5],
          ],
          SCANS,
        ),
      }),
    ],
    changes: [
      change(1, "written", "11-18 10:20", "ben"),
      change(1, "silent", "11-18 10:21", "ben"),
      change(1, "live", "11-23 09:10", "ben", { share: 0.1 }),
      change(1, "ended", "11-27 00:00", null, {
        reason: "47 of its last 200 known hits were wrong",
      }),
    ],
  },
  {
    rule: 3,
    versions: [
      version({
        ...MUCH,
        version: 1,
        conditions: [when("total_length_of_fwd_packet", ">", 1e9)],
        written_ms: at("12-03 14:18"),
        state: "live",
        share: 0.1,
        since_ms: at("12-03 14:20"),
        until_ms: at("12-22 09:15"),
        record: record(
          "12-03 14:20",
          [
            ["12-03", 5040, [1, 0, 0], [6, 0, 0], 2],
            ["12-04", 12_080, [4, 1, 0], [11, 0, 0], 5],
            ["12-05", 6420, [0, 0, 0], [2, 0, 0], 1],
            ["12-06", 5890, [0, 1, 0], [1, 0, 0], 0],
            ["12-07", 12_450, [6, 0, 0], [14, 1, 0], 4],
            ["12-08", 12_940, [9, 2, 0], [12, 0, 0], 6],
            ["12-09", 13_020, [5, 1, 2], [8, 0, 2], 3],
            ["12-10", 4118, [1, 0, 4], [1, 0, 3], 0],
          ],
          [
            copy("12-09 21:12", 0.201, 1.12e8, [1_204_551, 602_180], [1_661_204_480, 29_104_552]),
            copy("12-08 20:47", 0.194, 1.09e8, [1_131_902, 565_870], [1_558_724_608, 27_260_418]),
            copy("12-08 13:05", 0.187, 1.04e8, [1_097_466, 548_690], [1_512_046_592, 26_391_704]),
            copy("12-07 21:31", 0.447, 1.17e8, [1_382_215, 690_704], [1_904_214_016, 32_058_990]),
            copy("12-06 03:10", 0.203, 1.15e8, [1_290_877, 645_300], [1_779_433_472, 30_415_126]),
            copy("12-04 20:58", 0.198, 1.08e8, [1_144_039, 571_920], [1_575_321_600, 27_446_832]),
          ],
        ),
      }),
      version({
        ...MUCH,
        version: 2,
        conditions: [when("total_length_of_fwd_packet", ">", 1e9), when("dst_port", "<", 1024)],
        written_ms: at("12-09 16:28"),
        state: "silent",
        since_ms: at("12-09 16:30"),
        until_ms: at("12-23 16:30"),
        record: record("12-09 16:30", [
          ["12-09", 3960, [2, 0, 1], [3, 0, 1], 1],
          ["12-10", 4118, [0, 0, 2], [1, 0, 1], 0],
        ]),
        missing: ["3 days on live traffic, so far 0.7", "50 hits whose truth is known, so far 6"],
      }),
    ],
    changes: [
      change(1, "written", "12-03 14:18", "ben"),
      change(1, "silent", "12-03 14:20", "ben"),
      change(1, "live", "12-08 09:15", "ben", { share: 0.1 }),
      change(2, "written", "12-09 16:28", "ben"),
      change(2, "silent", "12-09 16:30", "ben"),
    ],
  },
  {
    rule: 4,
    versions: [
      version({
        version: 1,
        name: "Badge readers report to the door server",
        conditions: [
          when("protocol", "=", 17),
          when("dst_port", "=", 4070),
          when("total_fwd_packet", "<=", 3),
        ],
        decision: "normal",
        written_ms: at("12-09 10:58"),
        state: "silent",
        since_ms: at("12-09 11:05"),
        until_ms: at("12-23 11:05"),
        record: record("12-09 11:05", [
          ["12-09", 7150, [391, 0, 28], [61, 0, 4], 75],
          ["12-10", 4118, [100, 0, 164], [3, 0, 15], 5],
        ]),
        missing: ["3 days on live traffic, so far 0.9"],
      }),
    ],
    changes: [
      change(1, "written", "12-09 10:58", "ana"),
      change(1, "silent", "12-09 11:05", "ana"),
    ],
  },
  {
    rule: 5,
    versions: [
      version({
        version: 1,
        name: "Slow requests to web servers",
        conditions: [
          when("dst_port", "=", 443),
          when("flow_duration", ">", 9e7),
          when("total_fwd_packet", "<", 12),
        ],
        decision: "attack",
        written_ms: at("12-10 08:05"),
      }),
    ],
    changes: [change(1, "written", "12-10 08:05", "ben")],
  },
];

export const OPTIONS: RuleOptions = {
  inputs: [
    { name: "protocol", usual_low: 6, usual_high: 17, named: { icmp: 1, tcp: 6, udp: 17 } },
    ...INPUTS.map((name) => {
      const [usual_low, usual_high] = USUAL[name];
      return { name, usual_low, usual_high, named: {} };
    }),
  ],
  past_days: 7,
  most_past_days: 28,
  shares: [0.01, 0.1, 0.5, 1],
  alone: 0.1,
};
