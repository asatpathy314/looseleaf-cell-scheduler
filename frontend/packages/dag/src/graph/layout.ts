/* Dagre layout for the tree views — port of
 * components/dependency-graph/utils/layout.ts (marimo). */

import { graphlib, layout } from "@dagrejs/dagre";
import type { Edge, Node } from "reactflow";

export type LayoutDirection = "TB" | "LR";

export function layoutElements<T>({
  nodes,
  edges,
  direction,
}: {
  nodes: Array<Node<T>>;
  edges: Edge[];
  direction: LayoutDirection;
}): { nodes: Array<Node<T>>; edges: Edge[] } {
  const g = new graphlib.Graph().setDefaultEdgeLabel(() => ({}));
  g.setGraph({
    rankdir: direction,
    nodesep: 120,
    ranksep: 160,
    // marimo's choice: trees are wide, longest-path ranks best.
    ranker: "longest-path",
  });

  edges.forEach((edge) => g.setEdge(edge.source, edge.target));
  nodes.forEach((node) =>
    g.setNode(node.id, {
      width: node.width ?? 0,
      height: node.height ?? 0,
    }),
  );

  layout(g);

  return {
    nodes: nodes.map((node) => {
      const { x, y } = g.node(node.id);
      // dagre yields node centers; reactflow positions are top-left
      // corners. Skipping this conversion overlaps variable-height
      // nodes.
      return {
        ...node,
        position: {
          x: x - (node.width ?? 0) / 2,
          y: y - (node.height ?? 0) / 2,
        },
      };
    }),
    edges,
  };
}
