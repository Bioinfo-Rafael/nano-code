import { describe, it, expect } from "vitest";
import { sum } from "./calculator";

describe("sum", () => {
  it("正の数同士の加算が正しく計算できること", () => {
    expect(sum(2, 3)).toBe(5);
  });

  it("負の数同士の加算が正しく計算できること", () => {
    expect(sum(-1, -5)).toBe(-6);
  });

  it("正の数と負の数の加算が正しく計算できること", () => {
    expect(sum(10, -3)).toBe(7);
  });

  it("小数の加算が正しく計算できること", () => {
    expect(sum(0.1, 0.2)).toBeCloseTo(0.3);
  });

  it("ゼロの加算が正しく計算できること", () => {
    expect(sum(5, 0)).toBe(5);
    expect(sum(0, 0)).toBe(0);
  });
});
