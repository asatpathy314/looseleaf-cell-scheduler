/* deriveEdges — docs/design/03 §5: an edge is solid iff its source is
 * the last-executed definer of a variable on it; single-def is not a
 * special case; a never-run notebook is all dashed. */

import { describe, expect, it } from "vitest";

import { deriveEdges, type CellInfo, type GraphVariable } from "../elements";

function cell(id: string, executionCount: number | null): CellInfo {
  return { id, code: "", index: 0, executionCount };
}

function edgeMap(cells: CellInfo[], vars: GraphVariable[]) {
  const out = new Map<string, { effective: boolean; names: string[] }>();
  for (const e of deriveEdges(cells, vars)) {
    out.set(`${e.from}->${e.to}`, e.info);
  }
  return out;
}

describe("deriveEdges — single definer", () => {
  const vars: GraphVariable[] = [{ name: "x", declaredBy: ["a"], usedBy: ["b"] }];

  it("is dashed when the definer never ran", () => {
    const m = edgeMap([cell("a", null), cell("b", null)], vars);
    expect(m.get("a->b")?.effective).toBe(false);
  });

  it("is solid once the definer has run", () => {
    const m = edgeMap([cell("a", 1), cell("b", null)], vars);
    expect(m.get("a->b")?.effective).toBe(true);
  });
});

describe("deriveEdges — multi-def", () => {
  const vars: GraphVariable[] = [{ name: "x", declaredBy: ["a", "b"], usedBy: ["c"] }];

  it("none ran → all dashed", () => {
    const m = edgeMap([cell("a", null), cell("b", null), cell("c", null)], vars);
    expect(m.get("a->c")?.effective).toBe(false);
    expect(m.get("b->c")?.effective).toBe(false);
  });

  it("one ran → that one solid, other dashed", () => {
    const m = edgeMap([cell("a", null), cell("b", 4), cell("c", null)], vars);
    expect(m.get("a->c")?.effective).toBe(false);
    expect(m.get("b->c")?.effective).toBe(true);
  });

  it("both ran → higher count solid", () => {
    const m = edgeMap([cell("a", 9), cell("b", 4), cell("c", null)], vars);
    expect(m.get("a->c")?.effective).toBe(true);
    expect(m.get("b->c")?.effective).toBe(false);
  });

  it("re-running the other definer flips the solid edge", () => {
    const before = edgeMap([cell("a", 1), cell("b", 2), cell("c", 3)], vars);
    expect(before.get("b->c")?.effective).toBe(true);
    const after = edgeMap([cell("a", 5), cell("b", 2), cell("c", 3)], vars);
    expect(after.get("a->c")?.effective).toBe(true);
    expect(after.get("b->c")?.effective).toBe(false);
  });
});

describe("deriveEdges — aggregation", () => {
  it("one edge per ordered pair; effective if any variable on it is", () => {
    const cells = [cell("a", 1), cell("b", 2), cell("c", null)];
    const vars: GraphVariable[] = [
      { name: "x", declaredBy: ["a", "b"], usedBy: ["c"] }, // b effective
      { name: "y", declaredBy: ["a"], usedBy: ["c"] }, // a effective (ran)
    ];
    const edges = deriveEdges(cells, vars);
    expect(edges).toHaveLength(2);
    const m = edgeMap(cells, vars);
    expect(m.get("a->c")?.names.sort()).toEqual(["x", "y"]);
    expect(m.get("a->c")?.effective).toBe(true); // via y
    expect(m.get("b->c")?.effective).toBe(true); // via x
  });

  it("drops self-edges", () => {
    const m = edgeMap([cell("a", 1)], [{ name: "x", declaredBy: ["a"], usedBy: ["a"] }]);
    expect(m.size).toBe(0);
  });
});

describe("deriveEdges — future-tense semantics on a textual cycle", () => {
  // cell 1: a = 1; b = 3   cell 2: b = a + 1   cell 3: a = b * 2 ; run 1→2→3
  const cells = [cell("c1", 1), cell("c2", 2), cell("c3", 3)];
  const vars: GraphVariable[] = [
    { name: "a", declaredBy: ["c1", "c3"], usedBy: ["c2"] },
    { name: "b", declaredBy: ["c1", "c2"], usedBy: ["c3"] },
  ];

  it("solid X→Y = 'run Y now, v comes from X': both 3→2 and 2→3 solid", () => {
    const m = edgeMap(cells, vars);
    expect(m.get("c3->c2")?.effective).toBe(true);  // run c2 now → a is c3's
    expect(m.get("c2->c3")?.effective).toBe(true);  // run c3 now → b is c2's
    expect(m.get("c1->c2")?.effective).toBe(false); // c1's a superseded
    expect(m.get("c1->c3")?.effective).toBe(false); // c1's b superseded
  });

  it("the rule does not depend on whether the reader has run", () => {
    const readerNotRun = [cell("c1", 1), cell("c2", null), cell("c3", 3)];
    const m = edgeMap(readerNotRun, vars);
    expect(m.get("c3->c2")?.effective).toBe(true);
  });
});
