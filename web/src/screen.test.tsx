import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import axe from "axe-core";
import { describe, expect, it, vi } from "vitest";
import { App } from "./App";
import { FakeService, PASSWORD, question, single } from "./fake-service";
import { showWidth } from "./test-setup";

const heading = (name: string | RegExp) => screen.findByRole("heading", { level: 2, name });
const answer = (name: string) => screen.getByRole<HTMLButtonElement>("button", { name });

/** Waits until a question is open and has been there long enough to take an answer. */
async function opened(name: string | RegExp) {
  await heading(name);
  await new Promise((settled) => setTimeout(settled, 450));
}

describe("signing in", () => {
  it("asks for name and password, says what is wrong, and opens the questions", async () => {
    const service = new FakeService(question("flood"));
    service.session = null;
    render(<App />);
    const user = userEvent.setup();
    await user.type(await screen.findByLabelText("Name"), "ana");
    await user.type(screen.getByLabelText("Password"), "wrong{Enter}");
    expect(await screen.findByText("Wrong name or password.")).toBeInTheDocument();
    await user.clear(screen.getByLabelText("Password"));
    await user.type(screen.getByLabelText("Password"), `${PASSWORD}{Enter}`);
    await opened(/1,191 events wait/);
    expect(screen.getByText("ana, reviewer")).toBeInTheDocument();
  });

  it("goes back to the form when the session ends or somebody signs out", async () => {
    const service = new FakeService(question("flood"));
    render(<App />);
    await opened(/1,191 events wait/);
    service.session = null;
    await userEvent.keyboard("a");
    expect(await screen.findByText(/session has ended/)).toBeInTheDocument();
    await userEvent.type(screen.getByLabelText("Name"), "ana");
    await userEvent.type(screen.getByLabelText("Password"), `${PASSWORD}{Enter}`);
    await opened(/1,191 events wait/);
    await userEvent.click(screen.getByRole("button", { name: "Sign out" }));
    expect(await screen.findByText("You have signed out.")).toBeInTheDocument();
    expect(service.session).toBeNull();
  });
});

describe("a question", () => {
  it("shows why the events wait, what they have in common, and what happened", async () => {
    new FakeService(question("flood"));
    render(<App />);
    await opened("tcp/<1024: 1,191 events wait");
    expect(screen.getByText(/1,201 events in the group, 20 or more sources, 1 destination/));
    expect(screen.getByText(/The model let them pass with a score of 0.258. An alarm begins/));
    expect(screen.getByRole("group", { name: "What are they?" })).toBeInTheDocument();
    const common = screen.getByRole("table", { name: "What they have in common" });
    const cells = within(common)
      .getAllByRole("row")
      .map((row) => Array.from(row.children, (cell) => cell.textContent));
    expect(cells.slice(1)).toEqual([
      ["Packets out", "8", "1 to 15", "as usual"],
      ["Bytes out", "87 to 95", "1 to 15", "higher"],
      ["Duration", "400 ms to 1.1 s", "1 to 59 s", "partly outside"],
      ["Destination port", "80", "", ""],
    ]);
    const history = screen.getByRole("heading", { name: "What happened" }).parentElement;
    const lines = within(history as HTMLElement)
      .getAllByRole("listitem")
      .map((line) => line.textContent);
    expect(lines[0]).toMatch(/^15 Jul.*Held tcp\/<1024, alarm: surge/);
    expect(lines[1]).toMatch(/^03:27Question 1, for the first 10 events.ben: normal \(26 Dec 2026/);
    expect(lines[2]).toBe("03:30Question 2, for the next 1,191.");
    expect(screen.getByText(/until the group has grown tenfold/)).toBeInTheDocument();
  });

  it("takes an answer by click, says what it decided, and opens the next one", async () => {
    const service = new FakeService(question("flood"), single("other"));
    render(<App />);
    await opened("tcp/<1024: 1,191 events wait");
    await userEvent.click(answer("Attack"));
    await opened("udp/<1024: 1 event waits");
    expect(service.given).toEqual([{ id: "flood", verdict: "attack", question: 2, change: false }]);
    expect(screen.getByRole("status")).toHaveTextContent(
      "Attack: 1,191 events of tcp/<1024 are decided.",
    );
    // the heading has the focus, so the next key press cannot answer by accident
    expect(await heading("udp/<1024: 1 event waits")).toHaveFocus();
  });

  it("does not take the second half of a double click for the next question", async () => {
    const service = new FakeService(question("flood"), single("other"));
    render(<App />);
    await opened(/tcp/);
    await userEvent.dblClick(answer("Normal"));
    await opened(/udp/);
    expect(service.given).toHaveLength(1);
  });

  it("is loaded again when the group has asked again meanwhile", async () => {
    const service = new FakeService(question("flood"));
    render(<App />);
    await opened("tcp/<1024: 1,191 events wait");
    service.replace("flood", { question: 3, waiting: 12_000, events: 12_010 });
    await userEvent.keyboard("n");
    await opened("tcp/<1024: 12,000 events wait");
    expect(screen.getByRole("status")).toHaveTextContent("The group has asked again");
    expect(service.given).toEqual([]);
    await userEvent.keyboard("n");
    await waitFor(() => expect(service.given).toHaveLength(1));
  });

  it("shows the answer of somebody who was faster", async () => {
    const service = new FakeService(question("flood"));
    render(<App />);
    await opened(/1,191 events wait/);
    const [first] = question("flood").answers;
    const theirs = {
      ...first,
      number: 2,
      question: 2,
      verdict: "attack",
      reviewer: "cem",
    } as const;
    service.replace("flood", { waiting: 0, answers: [theirs as never] });
    await userEvent.keyboard("n");
    expect(await screen.findByText("cem answered: attack.")).toBeInTheDocument();
    expect(service.given).toEqual([]);
  });

  it("can get another answer, but only on purpose", async () => {
    const service = new FakeService(question("flood"));
    render(<App />);
    await opened(/1,191 events wait/);
    await userEvent.keyboard("a");
    expect(await screen.findByText(/Nothing waits/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("link", { name: "Open it again" }));
    await opened("tcp/<1024: 1,201 events decided");
    await userEvent.keyboard("n");
    expect(service.given).toHaveLength(1);
    await userEvent.keyboard("c");
    await userEvent.keyboard("n");
    expect(await screen.findByText("ana answered: normal.")).toBeInTheDocument();
    expect(service.given[1]).toMatchObject({ verdict: "normal", change: true });
  });

  it("about a single event of a source without groups promises nothing about later ones", async () => {
    new FakeService(single("one", { asks_again_at: null }));
    render(<App />);
    await opened("udp/<1024: 1 event waits");
    expect(screen.getByText("Decides this event.")).toBeInTheDocument();
    expect(screen.getByRole("group", { name: "What is it?" })).toBeInTheDocument();
    // its values stand in one table, and the other one has what is left to say about it
    expect(screen.getByRole("table", { name: "Its values" })).toBeInTheDocument();
    const event = screen.getByRole("table", { name: "The event" });
    const titles = within(event).getAllByRole("rowheader");
    expect(titles.map((title) => title.textContent)).toEqual([
      "Time",
      "Score",
      "Source",
      "Destination",
    ]);
  });
});

describe("keys", () => {
  it("move through the list and answer", async () => {
    const service = new FakeService(question("flood"), single("one"), single("two"));
    render(<App />);
    await opened(/tcp/);
    const chosen = () => document.querySelector(".queue [aria-current]")?.getAttribute("href");
    await userEvent.keyboard("j");
    expect(chosen()).toBe("#/groups/one");
    await userEvent.keyboard("jj");
    expect(chosen()).toBe("#/groups/two");
    await userEvent.keyboard("k");
    await opened(/udp/);
    await userEvent.keyboard("s");
    await waitFor(() => expect(service.given).toMatchObject([{ id: "one", verdict: "unsure" }]));
    expect(chosen()).toBe("#/groups/two");
  });

  it("do nothing together with other keys or while one is held down", async () => {
    const service = new FakeService(question("flood"));
    render(<App />);
    await opened(/tcp/);
    await userEvent.keyboard("{Control>}a{/Control}{Meta>}n{/Meta}");
    const held = new KeyboardEvent("keydown", { key: "a", repeat: true, bubbles: true });
    document.body.dispatchEvent(held);
    expect(service.given).toEqual([]);
    await userEvent.keyboard("a");
    await waitFor(() => expect(service.given).toHaveLength(1));
  });

  it("are explained and can be switched off", async () => {
    const service = new FakeService(question("flood"));
    render(<App />);
    await opened(/tcp/);
    await userEvent.keyboard("?");
    const help = screen.getByRole("dialog", { name: "Keys" });
    expect(within(help).getByText("Next question")).toBeInTheDocument();
    await userEvent.click(within(help).getByRole("checkbox", { name: "Use these keys" }));
    await userEvent.keyboard("a");
    expect(service.given).toEqual([]);
    expect(answer("Attack")).not.toHaveAttribute("aria-keyshortcuts");
    expect(window.localStorage.getItem("keys")).toBe("no");
  });
});

describe("the page", () => {
  it("lets a viewer look and not answer", async () => {
    const service = new FakeService(question("flood"));
    service.session = { name: "vic", role: "viewer", expires_at: 0 };
    render(<App />);
    await heading(/1,191 events wait/);
    expect(screen.queryByRole("button", { name: "Attack" })).toBeNull();
    expect(screen.getByText(/waits for a reviewer/)).toBeInTheDocument();
    await userEvent.keyboard("a");
    expect(service.given).toEqual([]);
  });

  it("shows the list first on a small screen", async () => {
    showWidth(390);
    new FakeService(question("flood"), single("one"));
    render(<App />);
    const list = await screen.findByRole("navigation", { name: "Questions" });
    expect(within(list).getByText("2 questions wait")).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: /events wait/ })).toBeNull();
    await userEvent.click(within(list).getByRole("link", { name: /1,191 events/ }));
    await opened(/1,191 events wait/);
    await userEvent.click(screen.getByRole("button", { name: "All questions" }));
    expect(screen.queryByRole("heading", { name: /events wait/ })).toBeNull();
    expect(window.location.hash).toBe("");
  });

  it("waits for a service that does not answer and goes on by itself", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const service = new FakeService(question("flood"));
    service.down = true;
    render(<App />);
    expect(await screen.findByText(/does not answer. Trying again/)).toBeInTheDocument();
    service.down = false;
    await vi.advanceTimersByTimeAsync(5000);
    await heading(/1,191 events wait/);
    service.down = true;
    await vi.advanceTimersByTimeAsync(10_000);
    await waitFor(() =>
      expect(screen.getByRole("alert")).toHaveTextContent("does not answer. Trying again."),
    );
    expect(screen.getByRole("heading", { name: /1,191 events wait/ })).toBeInTheDocument();
    service.down = false;
    await vi.advanceTimersByTimeAsync(10_000);
    await waitFor(() => expect(screen.getByRole("alert")).toBeEmptyDOMElement());
    vi.useRealTimers();
  });

  it("says what serves, whether it is good enough, and what is held", async () => {
    const service = new FakeService(question("flood"));
    const { errors } = service.status;
    service.status = {
      ...service.status,
      held: [{ part: "udp/<1024, alarm", since_ms: 0, reason: "surge", confirmed: false }],
      trial: { version: "3", kind: "trial", since_ms: Date.UTC(2017, 6, 14) },
      errors: { ...errors, missed: { value: 0.2, low: 0.1, high: 0.3, n: 50, limit: 0.05 } },
      drift: [{ window_id: "w", detected_at: 0, severity: "HIGH", signals: { psi: 0.4 } }],
    };
    render(<App />);
    const state = await screen.findByRole("region", { name: "State of the system" });
    expect(state).toHaveTextContent("Version 2, since 16 Jul");
    expect(state).toHaveTextContent("Alarm from 0.334, review from 0.177");
    expect(state).toHaveTextContent("Outside the limits");
    expect(state).toHaveTextContent("False alarms 2.8% (limit 3%), missed 20% (limit 5%)");
    expect(state).toHaveTextContent("Version 3 on trial since 14 Jul");
    expect(state).toHaveTextContent("Held: udp/<1024, alarm");
    expect(state).toHaveTextContent("HIGH drift");
  });

  it("has nothing that the accessibility rules of axe refuse", async () => {
    const service = new FakeService(question("flood"), single("one"));
    const { container } = render(<App />);
    await opened(/tcp/);
    const found = async () => {
      const { violations } = await axe.run(container, {
        rules: { "color-contrast": { enabled: false } },
      });
      return violations.map(({ id, nodes }) => `${id}: ${nodes.map(({ html }) => html)}`);
    };
    expect(await found()).toEqual([]);
    await userEvent.click(screen.getByRole("button", { name: "Keys" }));
    expect(await found()).toEqual([]);
    service.session = null;
    await userEvent.click(screen.getByRole("button", { name: "Close" }));
    await userEvent.keyboard("j");
    await screen.findByText(/session has ended/);
    expect(await found()).toEqual([]);
  });
});
