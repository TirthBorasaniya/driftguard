import { act, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import axe from "axe-core";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Demo } from "./Demo";
import { GROUPS, OPTIONS, RULES, STATUS } from "./data";
import page from "./index.html?raw";
import { answer } from "./service";

const heading = (name: string | RegExp) => screen.findByRole("heading", { level: 2, name });
const listed = async (name: string) =>
  within(await screen.findByRole("navigation", { name })).findAllByRole("link");
const sum = (numbers: number[]) => numbers.reduce((total, number) => total + number, 0);

beforeEach(() => vi.stubGlobal("fetch", answer));

describe("the demo", () => {
  it("starts from its page, says what it is, and asks nobody for a name", async () => {
    document.body.innerHTML = page.slice(page.indexOf("<body>"));
    await act(() => import("./main"));
    await heading("tcp/<1024: 1,191 events wait");
    const label = screen.getByRole("complementary", { name: "Demo" });
    expect(label).toHaveTextContent("Demo with made-up data, read-only.");
    expect(screen.getByText("visitor, viewer")).toBeInTheDocument();
    expect(screen.queryByLabelText("Password")).toBeNull();
    expect(screen.queryByRole("button", { name: "Sign out" })).toBeNull();
    // the browser refuses a request that leaves the page, whoever makes it
    expect(page).toContain("default-src 'self'; connect-src 'none'");
    document.body.innerHTML = "";
  });

  it("shows every question", async () => {
    render(<Demo />);
    const links = await listed("Questions");
    expect(links).toHaveLength(GROUPS.length);
    for (const [i, { segment, waiting }] of GROUPS.entries()) {
      await userEvent.click(links[i] as HTMLElement);
      const wait =
        waiting === 1 ? "1 event waits" : `${waiting.toLocaleString("en-US")} events wait`;
      await heading(`${segment}: ${wait}`);
      expect(screen.getByText(/waits for a reviewer/)).toBeInTheDocument();
    }
    expect(screen.getByRole("alert")).toBeEmptyDOMElement();
    expect(screen.getByRole("status")).toBeEmptyDOMElement();
  });

  it("shows every rule", async () => {
    render(<Demo />);
    await userEvent.click(await screen.findByRole("link", { name: "Rules" }));
    const links = await listed("Rules");
    expect(links).toHaveLength(RULES.length);
    for (const link of links) {
      await userEvent.click(link);
      await heading(link.querySelector("strong")?.textContent ?? "");
    }
    expect(screen.getByRole("alert")).toBeEmptyDOMElement();
    expect(screen.getByRole("status")).toBeEmptyDOMElement();
  });

  it("offers nothing that would change something", async () => {
    render(<Demo />);
    await heading(/1,191 events wait/);
    await userEvent.keyboard("ansc");
    const buttons = () => screen.getAllByRole("button").map((button) => button.textContent);
    expect(buttons()).toEqual(["Keys", "All questions"]);
    await userEvent.click(screen.getByRole("link", { name: "Rules" }));
    await heading("Copies to the backup server");
    expect(buttons()).toEqual(["All rules"]);
    expect(screen.queryByRole("link", { name: "Write a rule" })).toBeNull();
    for (const method of ["POST", "DELETE"]) {
      expect((await answer("/groups/requests/answer", { method })).status).toBe(403);
    }
  });

  it("has nothing that the accessibility rules of axe refuse", async () => {
    const { container } = render(<Demo />);
    const refused = async () => {
      const rules = { "color-contrast": { enabled: false } };
      const { violations } = await axe.run(container, { rules });
      return violations.map(({ id, nodes }) => `${id}: ${nodes.map(({ html }) => html)}`);
    };
    await heading(/1,191 events wait/);
    expect(await refused()).toEqual([]);
    await userEvent.click(screen.getByRole("link", { name: "Rules" }));
    await heading("Copies to the backup server");
    expect(await refused()).toEqual([]);
  });
});

describe("the made-up data", () => {
  it("has questions that fit the times, the scores, and the growth of their group", () => {
    const { threshold, review_threshold } = STATUS.model ?? {};
    expect(GROUPS.map(({ first_ms }) => first_ms)).toEqual(
      GROUPS.map(({ first_ms }) => first_ms).sort((one, other) => one - other),
    );
    for (const { id, questions, reason, low_score, high_score, ...group } of GROUPS) {
      // it asks at the first event, and again each time it has grown tenfold
      const before = questions.map((_, i) => sum(questions.slice(0, i).map((one) => one.events)));
      expect(before, id).toEqual([0, 10, 100, 1000].slice(0, questions.length));
      expect(questions[0]?.asked_ms, id).toBe(group.first_ms);
      expect(questions.at(-1)?.asked_ms, id).toBeLessThanOrEqual(group.last_ms);
      expect(group.last_ms, id).toBeLessThanOrEqual(STATUS.newest_event_ms ?? 0);
      if (reason === "near the threshold") {
        expect(low_score, id).toBeGreaterThanOrEqual(review_threshold ?? 1);
        expect(high_score, id).toBeLessThan(threshold ?? 0);
      }
    }
  });

  it("has rules whose mistakes and conditions are those of their numbers", () => {
    const inputs = OPTIONS.inputs.map(({ name }) => name);
    for (const { conditions, decision, record, since_ms } of RULES.flatMap(
      ({ versions }) => versions,
    )) {
      expect(inputs).toEqual(expect.arrayContaining(conditions.map(({ input }) => input)));
      if (record === null) {
        continue;
      }
      const { total, days, examples } = record;
      expect(record.first_ms).toBe(since_ms);
      expect(examples).toHaveLength(Math.min(total.changed.wrong + total.same.wrong, 10));
      for (const { event_time, model_decision } of examples) {
        const day = days.findLast(({ day_ms }) => day_ms <= event_time);
        const met = model_decision === decision ? day?.same : day?.changed;
        expect(met?.wrong).toBeGreaterThan(0);
      }
    }
  });
});
