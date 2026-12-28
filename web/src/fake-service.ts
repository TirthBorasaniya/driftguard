import { vi } from "vitest";
import type {
  Answer,
  Group,
  GroupDetail,
  MeasuredVersion,
  NewRule,
  PastRun,
  RuleDetail,
  RuleOptions,
  RuleRecord,
  RuleStep,
  SignedIn,
  Status,
} from "./api-types";

const MINUTE = 60_000;
export const MORNING = Date.UTC(2017, 6, 16, 3, 27);
export const PASSWORD = "correct horse battery";

export function question(id: string, changes: Partial<GroupDetail> = {}): GroupDetail {
  return {
    id,
    reason: "near the threshold",
    segment: "tcp/<1024",
    model_version: "2",
    model_decision: "normal",
    threshold: 0.334,
    review_threshold: 0.177,
    low_score: 0.258,
    high_score: 0.258,
    first_ms: MORNING,
    last_ms: MORNING + 42 * MINUTE,
    events: 1201,
    waiting: 1191,
    question: 2,
    newest_event: `${id}-newest`,
    common: [
      { name: "total_fwd_packet", low: 8, high: 8, usual_low: 1, usual_high: 15 },
      { name: "total_length_of_fwd_packet", low: 87, high: 95, usual_low: 1, usual_high: 15 },
      { name: "flow_duration", low: 0.4e6, high: 1.1e6, usual_low: 1e6, usual_high: 5.9e7 },
      { name: "dst_port", low: 80, high: 80, usual_low: 53, usual_high: 52_000 },
    ],
    hosts: { source: 20, destination: 1 },
    asks_again_at: 10,
    questions: [
      { number: 1, asked_ms: MORNING, events: 10 },
      { number: 2, asked_ms: MORNING + 3 * MINUTE, events: 1191 },
    ],
    answers: [
      {
        number: 1,
        question: 1,
        verdict: "normal",
        reviewer: "ben",
        answered_at: Date.UTC(2026, 11, 26, 17, 44),
        seen: 1,
      },
    ],
    examples: [
      {
        event_id: `${id}-newest`,
        event_time: MORNING + 42 * MINUTE,
        score: 0.258,
        why: "newest",
        values: { total_fwd_packet: 8, dst_port: 80 },
        hosts: { source: "284824d8f010", destination: "2de808bed132" },
      },
    ],
    actions: [
      {
        at_ms: MORNING - 24 * 60 * MINUTE,
        kind: "hold",
        reason: "surge",
        evidence: { part: "tcp/<1024, alarm" },
      },
    ],
    ...changes,
  };
}

/** One event that is like no other. */
export const single = (id: string, changes: Partial<GroupDetail> = {}) =>
  question(id, {
    segment: "udp/<1024",
    events: 1,
    waiting: 1,
    question: 1,
    questions: [{ number: 1, asked_ms: MORNING, events: 1 }],
    answers: [],
    actions: [],
    ...changes,
  });

const DAY = 24 * 60 * MINUTE;
const TODAY = Date.UTC(2017, 6, 16);
const NONE = { hits: 0, right: 0, wrong: 0, unknown: 0 };

/** Two days on which a rule for attacks has met something. */
export const RECORD: RuleRecord = {
  first_ms: TODAY - DAY,
  end_ms: TODAY + DAY,
  total: {
    day_ms: TODAY - DAY,
    events: 3000,
    changed: { hits: 412, right: 371, wrong: 9, unknown: 32 },
    same: { hits: 1903, right: 1880, wrong: 23, unknown: 0 },
    left: 57,
  },
  days: [
    {
      day_ms: TODAY - DAY,
      events: 1500,
      changed: { hits: 400, right: 365, wrong: 5, unknown: 30 },
      same: NONE,
      left: 50,
    },
    {
      day_ms: TODAY,
      events: 1500,
      changed: { hits: 12, right: 6, wrong: 4, unknown: 2 },
      same: NONE,
      left: 7,
    },
  ],
  examples: [
    {
      event_id: "mistake",
      event_time: MORNING,
      score: 0.12,
      model_decision: "normal",
      truth: "normal",
      values: { protocol: 6, flow_duration: 9e7, dst_port: 80 },
    },
  ],
};

export function version(changes: Partial<MeasuredVersion> = {}): MeasuredVersion {
  return {
    version: 1,
    name: "slow requests",
    conditions: [
      { input: "protocol", test: "=", value: 6 },
      { input: "flow_duration", test: ">", value: 6e7 },
    ],
    decision: "attack",
    written_ms: MORNING,
    state: "draft",
    share: 0,
    since_ms: null,
    until_ms: null,
    record: null,
    missing: [],
    asked: null,
    ...changes,
  };
}

/** A version that is checked on live traffic. */
export const silent = (changes: Partial<MeasuredVersion> = {}) =>
  version({
    state: "silent",
    since_ms: TODAY - DAY,
    until_ms: TODAY + 13 * DAY,
    record: RECORD,
    ...changes,
  });

export function rule(number: number, ...versions: MeasuredVersion[]): RuleDetail {
  const written = { kind: "written", share: null, reason: null, person: "ana", event_ms: MORNING };
  return {
    rule: number,
    versions,
    changes: versions.map((one) => ({ ...written, version: one.version, changed_at: TODAY })),
  };
}

const OPTIONS: RuleOptions = {
  inputs: [
    { name: "protocol", usual_low: 6, usual_high: 17, named: { icmp: 1, tcp: 6, udp: 17 } },
    { name: "flow_duration", usual_low: 1e6, usual_high: 5.9e7, named: {} },
    { name: "dst_port", usual_low: null, usual_high: null, named: {} },
  ],
  past_days: 7,
  most_past_days: 28,
  shares: [0.01, 0.1, 0.5, 1],
  alone: 0.1,
};

const STATUS: Status = {
  dataset: "cicids2017",
  strategy: "error_triggered",
  newest_event_ms: MORNING + 90 * MINUTE,
  judged_ms: MORNING,
  model: { version: "2", since_ms: MORNING, threshold: 0.334, review_threshold: 0.177, recall: 1 },
  trial: null,
  held: [],
  errors: {
    false_alarms: { value: 0.028, low: 0.017, high: 0.046, n: 500, limit: 0.03 },
    missed: { value: 0.002, low: 0, high: 0.011, n: 500, limit: 0.055 },
  },
  drift: [],
  questions: { waiting: 0, asked: 34, room: 17 },
};

/**
 * The review service as far as the page knows it: it keeps questions and answers, refuses what the
 * real one refuses, and notes every answer in `given`.
 */
export class FakeService {
  questions: GroupDetail[];
  status = STATUS;
  session: SignedIn | null = { name: "ana", role: "reviewer", expires_at: 0 };
  down = false;
  given: (Answer & { id: string })[] = [];
  rules: RuleDetail[] = [];
  steps: (RuleStep & { rule: number; version: number })[] = [];
  runs: PastRun[] = [];

  constructor(...questions: GroupDetail[]) {
    this.questions = questions;
    vi.stubGlobal("fetch", (path: string, options?: RequestInit) => this.fetch(path, options));
  }

  private async fetch(path: string, options: RequestInit = {}): Promise<Response> {
    if (this.down) {
      throw new TypeError("Failed to fetch");
    }
    const body = options.body ? JSON.parse(String(options.body)) : undefined;
    const [status, answer] = this.answer(`${options.method ?? "GET"} ${path}`, body);
    return new Response(status === 204 ? null : JSON.stringify(answer), { status });
  }

  private answer(call: string, body: unknown): [number, unknown] {
    if (call === "POST /session") {
      const { name, password } = body as { name: string; password: string };
      if (password !== PASSWORD) {
        return [401, { detail: "wrong name or password" }];
      }
      this.session = { name, role: name === "vic" ? "viewer" : "reviewer", expires_at: 0 };
      return [200, this.session];
    }
    if (this.session === null) {
      return [401, { detail: "sign in first" }];
    }
    if (call === "GET /session") {
      return [200, this.session];
    }
    if (call === "DELETE /session") {
      this.session = null;
      return [204, null];
    }
    if (call === "GET /status") {
      return [200, this.status];
    }
    if (call.includes(" /rules")) {
      return this.rule(call, body);
    }
    if (call.startsWith("GET /groups?")) {
      const open: Group[] = this.questions.filter(({ waiting }) => waiting > 0);
      return [200, { dataset: "cicids2017", waiting: open.length, groups: open }];
    }
    const [, method, id] = /^(\w+) \/groups\/([^/]+)/.exec(call) ?? [];
    const found = this.questions.find((other) => other.id === decodeURIComponent(id ?? ""));
    if (!found) {
      return [404, { detail: "no such group" }];
    }
    return method === "GET" ? [200, found] : this.decide(found, body as Answer);
  }

  private rule(call: string, body: unknown): [number, unknown] {
    if (call === "GET /rules") {
      return [200, { dataset: "cicids2017", rules: this.rules }];
    }
    if (call === "GET /rules/options") {
      return [200, OPTIONS];
    }
    if (call === "POST /rules/past") {
      this.runs.push(body as PastRun);
      const { days } = body as PastRun;
      return (days ?? 0) > OPTIONS.most_past_days
        ? [422, { detail: "a rule runs over at most 28 days" }]
        : [200, RECORD];
    }
    if (call === "POST /rules") {
      return [200, this.keep(body as NewRule)];
    }
    const [, id, number] = /^\w+ \/rules\/(\d+)(?:\/versions\/(\d+))?$/.exec(call) ?? [];
    const found = this.rules.find((other) => other.rule === Number(id));
    const own = found?.versions.find((other) => other.version === Number(number));
    if (!found || (number !== undefined && !own)) {
      return [404, { detail: "no such rule" }];
    }
    if (own) {
      const step = body as RuleStep;
      this.steps.push({ rule: found.rule, version: own.version, ...step });
      this.step(own, step);
    }
    return [200, found];
  }

  private keep({ rule: number, ...draft }: NewRule): RuleDetail {
    const old = this.rules.find((other) => other.rule === number);
    const before = old?.versions ?? [];
    const written = version({ ...draft, version: before.length + 1 });
    const kept = rule(number ?? this.rules.length + 1, ...before, written);
    this.rules = [...this.rules.filter((other) => other !== old), kept];
    return kept;
  }

  /** What the real service does with a step; `alone` is as in its settings. */
  private step(own: MeasuredVersion, { to, share }: RuleStep): void {
    const person = this.session?.name ?? "";
    if (to === "silent") {
      Object.assign(own, silent(), { name: own.name });
    } else if (to === "ended") {
      own.state = "ended";
    } else if (to === "live" && typeof share === "number") {
      const second = own.asked?.share === share && own.asked.person !== person;
      const alone = share <= OPTIONS.alone && own.missing.length === 0;
      if (second || alone || share < own.share) {
        Object.assign(own, { state: "live", share, asked: null });
      } else {
        own.asked = { share, person, reason: null };
      }
    }
  }

  private decide(found: GroupDetail, answer: Answer): [number, unknown] {
    if (answer.question !== found.question) {
      return [409, { detail: "the group has asked again; load it once more" }];
    }
    if (found.waiting === 0 && !answer.change) {
      return [409, { detail: "this question has its answer already" }];
    }
    this.given.push({ id: found.id, ...answer });
    const decided = found.waiting || found.events;
    const number = found.answers.length + 1;
    const { question, verdict } = answer;
    const reviewer = this.session?.name ?? "";
    this.replace(found.id, {
      waiting: 0,
      answers: [
        ...found.answers,
        { number, question, verdict, reviewer, answered_at: 0, seen: found.events },
      ],
    });
    return [200, { decided }];
  }

  /** Something happens to a group while the page is open. */
  replace(id: string, changes: Partial<GroupDetail>): void {
    this.questions = this.questions.map((old) => (old.id === id ? { ...old, ...changes } : old));
  }
}
