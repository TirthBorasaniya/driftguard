import { describe, expect, it } from "vitest";
import {
  between,
  compared,
  counted,
  events,
  featureName,
  featureValue,
  percent,
  span,
} from "./format";

const at = (day: number, hour: number, minute: number) => Date.UTC(2017, 6, day, hour, minute);

describe("format", () => {
  it("names the day of a group only when it is not the newest one", () => {
    const newest = at(16, 5, 0);
    expect(span(at(16, 3, 27), at(16, 4, 9), newest)).toBe("03:27 to 04:09");
    expect(span(at(16, 3, 27), at(16, 3, 27) + 20_000, newest)).toBe("03:27");
    expect(span(at(15, 3, 27), at(15, 4, 9), newest)).toBe("15 Jul, 03:27 to 04:09");
    expect(span(at(15, 23, 50), at(16, 0, 10), newest)).toBe("15 Jul, 23:50 to 16 Jul, 00:10");
  });

  it("gives durations a unit that fits, and keeps ports as they are", () => {
    const durations = [32, 999, 1500, 2.5e5, 1e6, 5.94e7, 9e7];
    expect(durations.map((value) => featureValue("flow_duration", value))).toEqual([
      "32 µs",
      "999 µs",
      "1.5 ms",
      "250 ms",
      "1 s",
      "59.4 s",
      "1.5 min",
    ]);
    expect(featureValue("dst_port", 52_000)).toBe("52000");
    // synthetic traffic has fractions where real traffic has none
    expect(featureValue("dst_port", 11.409)).toBe("11");
    expect(featureValue("total_fwd_packet", 0.536)).toBe("1");
    expect(featureValue("total_length_of_fwd_packet", 11_600)).toBe("11,600");
    expect(featureValue("same_srv_rate", 0.1234)).toBe("0.123");
    expect(featureName("same_srv_rate")).toBe("same srv rate");
  });

  it("names a unit once if both ends of a range have it", () => {
    expect(between("31 µs", "34 µs")).toBe("31 to 34 µs");
    expect(between("400 ms", "1.1 s")).toBe("400 ms to 1.1 s");
    expect(between("8", "9")).toBe("8 to 9");
    expect(between("1 s", "1 s")).toBe("1 s");
  });

  it("compares a group with what is usual", () => {
    const range = (low: number, high: number) =>
      compared({ name: "count", low, high, usual_low: 2, usual_high: 9 });
    expect([range(2, 9), range(1, 1), range(10, 12), range(1, 3), range(8, 10)]).toEqual([
      "as usual",
      "lower",
      "higher",
      "partly outside",
      "partly outside",
    ]);
    expect(compared({ name: "count", low: 1, high: 1, usual_low: null, usual_high: null })).toBe(
      "",
    );
  });

  it("writes amounts", () => {
    expect(counted(1, "attack that both miss", "attacks that both miss")).toBe(
      "1 attack that both miss",
    );
    expect([events(1), events(1200), percent(0.028), percent(0)]).toEqual([
      "1 event",
      "1,200 events",
      "2.8%",
      "0%",
    ]);
  });
});
