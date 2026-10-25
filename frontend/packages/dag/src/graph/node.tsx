/* Custom cell node — the counterpart of marimo's custom-node.tsx with
 * TinyCode replaced by a plain <pre> snippet (CodeMirror embedding is
 * a polish item). Handles on all four sides so both the column view
 * (left/right curves) and the tree views (top/bottom or left/right)
 * connect cleanly. */

import React, { memo } from "react";
import type { NodeProps } from "reactflow";
import { Handle, Position, useStore } from "reactflow";

import type { NodeData } from "./elements";

export const CellNode = memo((props: NodeProps<NodeData>) => {
  const { cell, direction } = props.data;
  // Full code rendered; the fixed-height box clips it (marimo's
  // TinyCode behavior — no hard line cut, no scroll). Hover shows the
  // full source; double-click jumps to the real cell.
  const snippet = cell.code.trim();

  // Mini Map: adapt node width to the panel width (marimo's
  // getWidth(reactFlowWidth): canvas minus padding, clamped 100..400).
  const flowWidth = useStore((s) => s.width);
  const columnWidth = Math.min(Math.max(flowWidth - 100, 100), 400);
  const width = direction === "column" ? columnWidth : undefined;

  return (
    <div
      className={
        "ll-dag-node" + (props.selected ? " ll-dag-node-selected" : "")
      }
      style={width !== undefined ? { width } : undefined}
      title={snippet}
    >
      <Handle type="target" position={Position.Top} id="t" />
      <Handle type="target" position={Position.Left} id="l" />
      <div className="ll-dag-node-header">
        cell [{cell.index + 1}]
      </div>
      <pre className="ll-dag-node-code">{snippet}</pre>
      <Handle type="source" position={Position.Bottom} id="b" />
      <Handle type="source" position={Position.Right} id="r" />
    </div>
  );
});
CellNode.displayName = "CellNode";

export const nodeTypes = { looseleafCell: CellNode };
