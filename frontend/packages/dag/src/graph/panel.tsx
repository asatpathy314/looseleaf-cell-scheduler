/* The dependency-graph panel — marimo's three views:
 *
 *   Mini Map        cells in notebook order, one column; edges are
 *                   revealed for the selected cell only
 *   Vertical Tree   the DAG, dagre rankdir=TB, nodes draggable
 *   Horizontal Tree the DAG, dagre rankdir=LR, nodes draggable
 *
 * Port of components/dependency-graph/{dependency-graph-minimap,
 * dependency-graph-tree,panels}.tsx. Edges carry no labels; variable
 * flow is inspected through the selection panel (click a node →
 * Inputs/Outputs variable lists with cell links; click an edge → the
 * variables crossing it), mirroring marimo's GraphSelectionPanel.
 * Multi-def variables get a ×N badge — Jupyter-only feature.
 */

import React, { useCallback, useEffect, useMemo, useState } from "react";
import ReactFlow, {
  Background,
  BackgroundVariant,
  Controls,
  PanOnScrollMode,
  ReactFlowProvider,
  useEdgesState,
  useNodesState,
} from "reactflow";
import type { Edge, Node } from "reactflow";

import "reactflow/dist/style.css";

import {
  buildColumnElements,
  buildTreeElements,
  type CellInfo,
  type GraphVariable,
  type NodeData,
} from "./elements";
import { layoutElements } from "./layout";
import { nodeTypes } from "./node";
import type { AnalyzerStatus, GraphDataProvider } from "./provider";

type View = "minimap" | "TB" | "LR";

type Selection =
  | { type: "node"; id: string }
  | {
      type: "edge";
      source: string;
      target: string;
      names: string[];
      effective: boolean;
    }
  | null;

interface PanelProps {
  provider: GraphDataProvider;
  onNavigate: (cellId: string) => void;
}

function useProviderData(provider: GraphDataProvider): {
  cells: CellInfo[];
  variables: GraphVariable[];
  status: AnalyzerStatus;
} {
  const [, setTick] = useState(0);
  useEffect(() => {
    const bump = () => setTick((t) => t + 1);
    provider.changed.connect(bump);
    return () => {
      provider.changed.disconnect(bump);
    };
  }, [provider]);
  return {
    cells: provider.cells,
    variables: provider.variables,
    status: provider.status,
  };
}

const VIEWS: Array<{ key: View; label: string }> = [
  { key: "minimap", label: "Mini Map" },
  { key: "TB", label: "Vertical Tree" },
  { key: "LR", label: "Horizontal Tree" },
];

interface FlowProps {
  cells: CellInfo[];
  variables: GraphVariable[];
  selection: Selection;
  onSelect: (selection: Selection) => void;
  onNavigate: (cellId: string) => void;
}

/** Mini Map: static notebook-order column; selected cell's edges only. */
const ColumnFlow: React.FC<FlowProps> = ({
  cells,
  variables,
  selection,
  onSelect,
  onNavigate,
}) => {
  const elements = useMemo(
    () => buildColumnElements(cells, variables),
    [cells, variables],
  );
  const selectedNode = selection?.type === "node" ? selection.id : null;
  const visibleEdges = useMemo(
    () =>
      selectedNode
        ? elements.edges.filter(
            (e) =>
              e.source === selectedNode || e.target === selectedNode,
          )
        : [],
    [elements.edges, selectedNode],
  );

  return (
    <ReactFlow
      nodes={elements.nodes}
      edges={visibleEdges}
      nodeTypes={nodeTypes}
      minZoom={1}
      maxZoom={1}
      panOnScroll={true}
      panOnScrollMode={PanOnScrollMode.Vertical}
      zoomOnScroll={false}
      nodesDraggable={false}
      nodesConnectable={false}
      onNodeClick={(_e, node) => onSelect({ type: "node", id: node.id })}
      onNodeDoubleClick={(_e, node) => onNavigate(node.id)}
      onEdgeClick={(_e, edge) =>
        onSelect({
          type: "edge",
          source: edge.source,
          target: edge.target,
          names: (edge.data as { names?: string[] })?.names ?? [],
          effective:
            (edge.data as { effective?: boolean })?.effective ?? true,
        })
      }
      onPaneClick={() => onSelect(null)}
      proOptions={{ hideAttribution: true }}
    />
  );
};

/** Tree views: dagre layout, draggable nodes (marimo behavior). */
const TreeFlow: React.FC<FlowProps & { direction: "TB" | "LR" }> = ({
  cells,
  variables,
  direction,
  onSelect,
  onNavigate,
}) => {
  const initial = useMemo(() => {
    const built = buildTreeElements(cells, variables);
    return layoutElements({ ...built, direction });
  }, [cells, variables, direction]);

  const [nodes, setNodes, onNodesChange] = useNodesState<NodeData>(
    initial.nodes,
  );
  const [edges, setEdges, onEdgesChange] = useEdgesState(initial.edges);

  // Re-layout when the notebook or DAG shape changes (drag positions
  // reset then — same trade-off as marimo's tree view).
  useEffect(() => {
    setNodes(initial.nodes);
    setEdges(initial.edges);
  }, [initial, setNodes, setEdges]);

  return (
    <ReactFlow
      nodes={nodes as Node<NodeData>[]}
      edges={edges as Edge[]}
      nodeTypes={nodeTypes}
      onNodesChange={onNodesChange}
      onEdgesChange={onEdgesChange}
      fitView={true}
      minZoom={0.2}
      maxZoom={2}
      fitViewOptions={{ minZoom: 0.5, maxZoom: 1.5 }}
      nodesConnectable={false}
      onNodeClick={(_e, node) => onSelect({ type: "node", id: node.id })}
      onNodeDoubleClick={(_e, node) => onNavigate(node.id)}
      onEdgeClick={(_e, edge) =>
        onSelect({
          type: "edge",
          source: edge.source,
          target: edge.target,
          names: (edge.data as { names?: string[] })?.names ?? [],
          effective:
            (edge.data as { effective?: boolean })?.effective ?? true,
        })
      }
      onPaneClick={() => onSelect(null)}
      proOptions={{ hideAttribution: true }}
    >
      <Background color="#ccc" variant={BackgroundVariant.Dots} />
      <Controls position="bottom-right" showInteractive={false} />
    </ReactFlow>
  );
};

/** Cell chip that jumps to the cell in the notebook. */
const CellChip: React.FC<{
  cellId: string;
  cells: CellInfo[];
  onNavigate: (cellId: string) => void;
}> = ({ cellId, cells, onNavigate }) => {
  const index = cells.find((c) => c.id === cellId)?.index;
  return (
    <button
      className="ll-dag-cell-chip"
      onClick={() => onNavigate(cellId)}
      title={cellId}
    >
      cell [{index !== undefined ? index + 1 : "?"}]
    </button>
  );
};

/** marimo GraphSelectionPanel equivalent: node → Inputs/Outputs. */
const SelectionDetails: React.FC<{
  selection: Selection;
  cells: CellInfo[];
  variables: GraphVariable[];
  onClear: () => void;
  onNavigate: (cellId: string) => void;
}> = ({ selection, cells, variables, onClear, onNavigate }) => {
  if (!selection) {
    return null;
  }

  const renderRows = (
    vars: GraphVariable[],
    linkedCells: (v: GraphVariable) => string[],
  ) =>
    vars.length === 0 ? (
      <div className="ll-dag-sel-empty">—</div>
    ) : (
      vars.map((v) => (
        <div className="ll-dag-sel-row" key={v.name}>
          <span className="ll-dag-var-name">
            {v.name}
            {v.declaredBy.length > 1 && (
              <span className="ll-dag-multidef-badge">
                ×{v.declaredBy.length}
              </span>
            )}
          </span>
          <span className="ll-dag-sel-cells">
            {linkedCells(v).map((cid) => (
              <CellChip
                key={cid}
                cellId={cid}
                cells={cells}
                onNavigate={onNavigate}
              />
            ))}
          </span>
        </div>
      ))
    );

  let body: React.ReactNode;
  let header: React.ReactNode;
  if (selection.type === "node") {
    const cellIndex = cells.find((c) => c.id === selection.id)?.index;
    const outputs = variables.filter((v) =>
      v.declaredBy.includes(selection.id),
    );
    const inputs = variables.filter((v) =>
      v.usedBy.includes(selection.id),
    );
    header = <b>cell [{cellIndex !== undefined ? cellIndex + 1 : "?"}]</b>;
    body = (
      <>
        <div className="ll-dag-sel-section">
          ⇤ Inputs {renderRows(inputs, (v) => v.declaredBy)}
        </div>
        <div className="ll-dag-sel-section">
          ⇥ Outputs {renderRows(outputs, (v) => v.usedBy)}
        </div>
      </>
    );
  } else {
    const byName = new Map(variables.map((v) => [v.name, v]));
    const edgeVars = selection.names
      .map((n) => byName.get(n))
      .filter((v): v is GraphVariable => Boolean(v));
    header = (
      <b>
        <CellChip
          cellId={selection.source}
          cells={cells}
          onNavigate={onNavigate}
        />{" "}
        →{" "}
        <CellChip
          cellId={selection.target}
          cells={cells}
          onNavigate={onNavigate}
        />
      </b>
    );
    body = (
      <>
        {!selection.effective && (
          <div className="ll-dag-sel-note">
            ┄ superseded / not yet executed — restore currently reads a
            different definition
          </div>
        )}
        <div className="ll-dag-sel-section">
          {renderRows(edgeVars, (v) => v.declaredBy)}
        </div>
      </>
    );
  }

  return (
    <div className="ll-dag-selection">
      <div className="ll-dag-sel-header">
        {header}
        <button className="ll-dag-sel-close" onClick={onClear}>
          ✕
        </button>
      </div>
      {body}
    </div>
  );
};

export const DagPanel: React.FC<PanelProps> = ({
  provider,
  onNavigate,
}) => {
  const { cells, variables, status } = useProviderData(provider);
  const [view, setView] = useState<View>("minimap");
  const [selection, setSelection] = useState<Selection>(null);

  const handleSelect = useCallback(
    (s: Selection) => setSelection(s),
    [],
  );

  const flowProps: FlowProps = {
    cells,
    variables,
    selection,
    onSelect: handleSelect,
    onNavigate,
  };

  return (
    <div className="ll-dag-panel">
      <div className="ll-dag-toolbar">
        {VIEWS.map(({ key, label }) => (
          <button
            key={key}
            className={
              "ll-dag-view-btn" +
              (view === key ? " ll-dag-view-btn-active" : "")
            }
            onClick={() => {
              setView(key);
              setSelection(null);
            }}
          >
            {label}
          </button>
        ))}
        <span className={`ll-dag-status ll-dag-status-${status.state}`}>
          {status.state === "loading"
            ? `analyzer: ${status.detail ?? "loading…"}`
            : status.state === "error"
              ? `analyzer error`
              : `${variables.length} vars`}
        </span>
      </div>
      {status.state === "error" && (
        <div className="ll-dag-error">{status.message}</div>
      )}
      <div className="ll-dag-flow">
        <ReactFlowProvider key={view}>
          {view === "minimap" ? (
            <ColumnFlow {...flowProps} />
          ) : (
            <TreeFlow {...flowProps} direction={view} />
          )}
        </ReactFlowProvider>
      </div>
      <SelectionDetails
        selection={selection}
        cells={cells}
        variables={variables}
        onClear={() => setSelection(null)}
        onNavigate={onNavigate}
      />
    </div>
  );
};
