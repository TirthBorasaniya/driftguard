import { vi } from "vitest";
import type { Answer, Group, GroupDetail, SignedIn, Status } from "./api-types";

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
