/* Element builders for the dependency graph views.
 *
 * Port of components/dependency-graph/elements.ts from the LooseLeaf
 * (marimo) repo with the jotai coupling removed: nodes carry plain
 * {id, code, index} cell info. Edges are derived exclusively from the
 * variables table — for each variable, declaredBy × usedBy — exactly
 * as in marimo. declaredBy may contain several cells (multi-def, the
 * normal case in Jupyter); every definer contributes edges.
 */

import type { Edge, Node } from "reactflow";
import { MarkerType } from "reactflow";

export interface CellInfo {
  id: string;
  code: string;
  index: number;
  // Jupyter execution counter (persisted in .ipynb, so usually
  // available on open). Resolves multi-def display: the last-executed
  // definer is the one restore actually reads (manifest
  // last-write-wins), so its edges draw solid.
  executionCount?: number | null;
}

export interface GraphVariable {
  name: string;
  declaredBy: string[];
  usedBy: string[];
  isImport?: boolean;
}

export interface NodeData {
  cell: CellInfo;
  direction: "column" | "tree";
}

const LINE_HEIGHT = 12;

// Same visual policy as marimo: the full code is rendered and the box
// clips it; height caps at 200px (marimo's getNodeHeight).
export function getNodeHeight(linesOfCode: number): number {
  return Math.min(linesOfCode * LINE_HEIGHT + 34, 200);
}

export interface EdgeInfo {
  names: string[];
  // At least one variable on this edge flows from its currently
  // effective definer (single definer, or last-executed one).
  effective: boolean;
}

/** Derive aggregated edges — one per ordered (from, to) cell pair.
 *
 * The graph draws *structure* (every def-use relation in the notebook
 * text) and uses executionCount only to mark which relations are
 * currently effective (docs/design/03 §5):
 *
 *   an edge is solid iff its source is the last-executed definer of a
 *   variable on that edge, among definers that have executed. Every
 *   other edge — superseded definers and definers that never ran — is
 *   dashed. Single-definer variables are not a special case.
 *
 * So the solid subgraph is exactly the closure input (03 §2), a
 * never-run notebook opens all dashed, and edges turn solid as cells
 * run / flip when an upstream definer is re-run. Display-only.
 */
export function deriveEdges(
  cells: CellInfo[],
  variables: GraphVariable[],
): Array<{ from: string; to: string; info: EdgeInfo }> {
  const execCount = new Map(
    cells.map((c) => [c.id, c.executionCount ?? null]),
  );
  const pairs = new Map<
    string,
    { from: string; to: string; info: EdgeInfo }
  >();
  for (const variable of variables) {
    const definers = variable.declaredBy;
    // Last-executed definer, or null if none of them ran.
    let effectiveDefiner: string | null = null;
    let best = -1;
    for (const d of definers) {
      const count = execCount.get(d);
      if (count != null && count > best) {
        best = count;
        effectiveDefiner = d;
      }
    }
    for (const fromId of definers) {
      for (const toId of variable.usedBy) {
        if (fromId === toId) {
          continue;
        }
        const key = `${fromId}->${toId}`;
        const isEffective = fromId === effectiveDefiner;
        const entry = pairs.get(key);
        if (entry) {
          entry.info.names.push(variable.name);
          entry.info.effective = entry.info.effective || isEffective;
        } else {
          pairs.set(key, {
            from: fromId,
            to: toId,
            info: {
              names: [variable.name],
              effective: isEffective,
            },
          });
        }
      }
    }
  }
  return [...pairs.values()];
}

// Superseded / unexecuted definer → potential-only flow.
const AMBIGUOUS_STYLE = {
  strokeDasharray: "6 4",
  stroke: "var(--jp-warn-color1)",
};

function makeNode(
  cell: CellInfo,
  direction: "column" | "tree",
  position: { x: number; y: number },
  width: number,
): Node<NodeData> {
  const lines = cell.code.trim().split("\n").length;
  const height = getNodeHeight(lines);
  return {
    id: cell.id,
    type: "looseleafCell",
    data: { cell, direction },
    position,
    // width/height inform the dagre layout; style sizes the actual
    // DOM (in reactflow v11 node.width/height are measured outputs,
    // not inputs — without style, wide code lines inflate the box
    // past what dagre assumed and adjacent nodes overlap). Column
    // view has no horizontal layout to protect: width comes from the
    // node component, adapting to the panel width (marimo behavior).
    width,
    height,
    style: direction === "tree" ? { width, height } : { height },
    draggable: direction === "tree",
    connectable: false,
  };
}

/** Mini Map view: cells stacked in notebook order; all edges built,
 * the panel filters them to the selected node (marimo behavior). */
export function buildColumnElements(
  cells: CellInfo[],
  variables: GraphVariable[],
): { nodes: Array<Node<NodeData>>; edges: Edge[] } {
  const nodes: Array<Node<NodeData>> = [];
  let y = 0;
  for (const cell of cells) {
    const node = makeNode(cell, "column", { x: 0, y }, 260);
    nodes.push(node);
    y += (node.height ?? 0) + 18;
  }

  const edges: Edge[] = deriveEdges(cells, variables).map(
    ({ from, to, info }) => ({
      id: `${from}-${to}`,
      source: from,
      target: to,
      type: "smoothstep",
      pathOptions: { offset: 24, borderRadius: 80 },
      data: info,
      style: info.effective ? undefined : AMBIGUOUS_STYLE,
      markerEnd: { type: MarkerType.Arrow },
    }),
  );
  return { nodes, edges };
}

/** Tree views (TB / LR): the real DAG, laid out by dagre. */
export function buildTreeElements(
  cells: CellInfo[],
  variables: GraphVariable[],
): { nodes: Array<Node<NodeData>>; edges: Edge[] } {
  // No labels on edges — variable flow is inspected by clicking a
  // node/edge (marimo's GraphSelectionPanel interaction).
  const edges: Edge[] = deriveEdges(cells, variables).map(
    ({ from, to, info }) => ({
      id: `${from}-${to}`,
      source: from,
      target: to,
      style: info.effective
        ? { strokeWidth: 2 }
        : { strokeWidth: 1.5, ...AMBIGUOUS_STYLE },
      data: info,
      markerEnd: { type: MarkerType.ArrowClosed },
    }),
  );

  const nodes = cells.map((cell) =>
    makeNode(cell, "tree", { x: 0, y: 0 }, 300),
  );
  return { nodes, edges };
}
