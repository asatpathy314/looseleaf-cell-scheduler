/* LooseLeaf DAG extension: edit-window speculation for JupyterLab/Lite.
 *
 * Port of the marimo integration's useDagDaemon hook
 * (frontend/src/core/dag/dag-daemon.tsx): observe notebook edits →
 * incremental sync into the Pyodide analysis worker → classify the
 * edited cell → fire /api/prefetch for GPU cells. The dedup key
 * (refs + refImports, both closure-derived) carries over unchanged —
 * typing inside a cell body cannot change it, so prefetch flood is
 * avoided without a debounce.
 *
 * Also hosts the visible dependency graph (graph/): marimo's
 * three-view panel (Mini Map / Vertical Tree / Horizontal Tree) fed
 * by the daemon's variables table.
 */

import type {
  JupyterFrontEnd,
  JupyterFrontEndPlugin,
} from "@jupyterlab/application";
import type { ICodeCellModel } from "@jupyterlab/cells";
import { PageConfig } from "@jupyterlab/coreutils";
import { INotebookTracker, NotebookActions } from "@jupyterlab/notebook";

import { DaemonClient } from "./daemon-client";
import type { DagMinDepsResult } from "./daemon-client";
import type { CellInfo } from "./graph/elements";
import { GraphDataProvider } from "./graph/provider";
import { DagGraphWidget } from "./graph/widget";
import {
  classifySpeculationTag,
  filterDepsForImports,
  type MinImportEntry,
} from "./speculation";

import "../style/index.css";

// Shared key with @looseleaf/jupyterlite-kernel's dag-bridge.ts.
const BRIDGE_KEY = "_looseleaf_dag_bridge";
// Reverse channel (kernel → dag): the LooseLeaf session id.
const SESSION_KEY = "_looseleaf_session_id";

// Version counter — deduplicates rapid-fire model change events
// (same role as _dagSyncVersion in dag-daemon.tsx).
let _syncVersion = 0;

const _lastPrefetchPayload: Record<string, string> = {};

function prefetchKey(
  refs: string[],
  refImports: MinImportEntry[],
): string {
  return (
    refs.join(",") +
    "|" +
    refImports.map((m) => `${m.module}:${m.definition}`).join(",")
  );
}

async function triggerPrefetch(
  serverUrl: string,
  cellId: string,
  deps: DagMinDepsResult,
): Promise<void> {
  const refImports = deps.refImports ?? [];
  const { refs, defs } = filterDepsForImports({
    refs: deps.minVars ?? [],
    defs: deps.defs ?? [],
    minImports: refImports,
  });

  const key = prefetchKey(refs, refImports);
  if (_lastPrefetchPayload[cellId] === key) {
    return;
  }
  // The kernel publishes the LooseLeaf session id on start (see the
  // kernel package's dag-bridge.ts). Until it exists there is nothing
  // to prefetch *for*; leave the dedup key unset so the next edit
  // retries once the session is up.
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const sessionId = ((globalThis as any)[SESSION_KEY] as string | undefined) ?? null;
  if (!sessionId) {
    return;
  }
  _lastPrefetchPayload[cellId] = key;

  try {
    await fetch(`${serverUrl}/api/prefetch`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        session_id: sessionId,
        cellId,
        refs,
        defs,
        refImports,
      }),
    });
  } catch {
    // speculation is best-effort
  }
}

function snapshotCells(tracker: INotebookTracker): CellInfo[] {
  const cells: CellInfo[] = [];
  const widget = tracker.currentWidget;
  if (!widget?.model) {
    return cells;
  }
  let index = 0;
  for (const cell of widget.model.cells) {
    if (cell.type === "code") {
      cells.push({
        id: cell.id,
        code: cell.sharedModel.getSource(),
        index,
        // Drives the solid/dashed multi-def rendering; persisted in
        // .ipynb so it's present on open, not only after running.
        executionCount: (cell as ICodeCellModel).executionCount ?? null,
      });
    }
    index++;
  }
  return cells;
}

const plugin: JupyterFrontEndPlugin<void> = {
  id: "@looseleaf/jupyterlab-dag:plugin",
  autoStart: true,
  requires: [INotebookTracker],
  activate: (app: JupyterFrontEnd, tracker: INotebookTracker) => {
    const serverUrl = (
      PageConfig.getOption("looseleafServerUrl") || ""
    ).replace(/\/$/, "");
    const pyodideUrl =
      PageConfig.getOption("looseleafPyodideUrl") ||
      "https://cdn.jsdelivr.net/pyodide/v0.26.2/full/pyodide.js";
    // Root-relative wheel paths must be absolutized before they reach
    // the worker (whose base URL is the extension bundle, not the
    // site root).
    const wheels = (PageConfig.getOption("looseleafWheels") || "")
      .split(",")
      .map((w) => w.trim())
      .filter(Boolean)
      .map((w) => new URL(w, document.baseURI).href);

    const client = new DaemonClient({ pyodideUrl, wheels });

    // ── Dependency graph panel ────────────────────────────────────
    const provider = new GraphDataProvider();
    const navigate = (cellId: string) => {
      const widget = tracker.currentWidget;
      if (!widget) {
        return;
      }
      const cell = widget.content.widgets.find(
        (w) => w.model.id === cellId,
      );
      if (cell) {
        void widget.content.scrollToCell(cell);
      }
    };
    const graphWidget = new DagGraphWidget(provider, navigate);
    app.shell.add(graphWidget, "right", { rank: 500 });
    // Reveal the panel on first load so the DAG is discoverable.
    void app.restored.then(() => {
      app.shell.activateById(graphWidget.id);
    });

    // ── Edit observation state (shared with the kernel bridge below) ──
    let previous: Record<string, string> = {};
    let previousCounts: Record<string, number | null> = {};

    // ── Kernel bridge ─────────────────────────────────────────────
    // (window global; see kernel's dag-bridge.ts for why
    // cross-plugin-registry sharing works this way.)
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    (globalThis as any)[BRIDGE_KEY] = {
      // The kernel reports an execution *before* replying, so the
      // daemon's execution counts are current for the next cell's
      // depsForCode (run-all builds the next request before JupyterLab's
      // model update → contentChanged → sync would land). Matches the
      // cell by exact source, like depsForCode does; a full sync with
      // the overridden count keeps the daemon's orphan sweep correct.
      noteExecuted: async (code: string, executionCount: number) => {
        const cellList = snapshotCells(tracker);
        const cells: Record<string, string> = {};
        const counts: Record<string, number | null> = {};
        let matched = false;
        for (const c of cellList) {
          cells[c.id] = c.code;
          let count = c.executionCount ?? null;
          if (c.code === code && (count === null || count < executionCount)) {
            count = executionCount;
            matched = true;
          }
          counts[c.id] = count;
        }
        if (!matched) {
          return;
        }
        previous = cells;
        previousCounts = counts;
        await client.sync(cells, [], [], counts);
      },
      depsForCode: async (code: string) => {
        const deps = await client.depsForCode(code);
        const refImports = deps.refImports ?? [];
        const { refs, defs } = filterDepsForImports({
          refs: deps.minVars ?? [],
          defs: deps.defs ?? [],
          minImports: refImports,
        });
        return {
          refs,
          defs,
          ref_imports: refImports,
          min_imports: deps.minImports ?? [],
          target: classifySpeculationTag(
            deps.effectiveImports ?? [],
            refImports,
            deps.isImportBlock,
          ),
        };
      },
    };

    // ── Edit observation → sync → classify → prefetch ─────────────
    const onChange = () => {
      const version = ++_syncVersion;
      queueMicrotask(async () => {
        if (version !== _syncVersion) {
          return;
        }
        const cellList = snapshotCells(tracker);
        // Panel shows notebook structure immediately, even while the
        // analyzer is still booting.
        provider.updateCells(cellList);

        const cells: Record<string, string> = {};
        const executionCounts: Record<string, number | null> = {};
        for (const c of cellList) {
          cells[c.id] = c.code;
          executionCounts[c.id] = c.executionCount ?? null;
        }
        const runIds = Object.keys(cells).filter(
          (id) => cells[id] !== previous[id],
        );
        const deleteIds = Object.keys(previous).filter(
          (id) => !(id in cells),
        );
        // A run changes executionCount with no code change; the closures
        // depend on it (last-executed-definer rule), so counts alone
        // are a reason to sync.
        const countsChanged = Object.keys(executionCounts).some(
          (id) => executionCounts[id] !== previousCounts[id],
        );
        if (
          runIds.length === 0 &&
          deleteIds.length === 0 &&
          !countsChanged
        ) {
          return;
        }
        previous = cells;
        previousCounts = executionCounts;

        try {
          await client.sync(cells, runIds, deleteIds, executionCounts);
          // The variables table refreshes via the worker's push channel
          // (client.onVariables → provider.updateVariables), emitted on
          // every sync — see the marimo "variables" op model. It is
          // deliberately NOT pulled here, so a burst of syncs at notebook
          // load cannot leave the panel stale by superseding each other.
          //
          // The prefetch below is speculative for THIS edit; skip it if a
          // newer edit has superseded us.
          if (version !== _syncVersion) {
            return;
          }

          if (runIds.length === 0) {
            return;
          }
          const lastId = runIds[runIds.length - 1];
          if (!cells[lastId]?.trim()) {
            return;
          }
          const deps = (await client.minDeps([lastId]))[lastId];
          if (version !== _syncVersion || !deps) {
            return;
          }
          const tag = classifySpeculationTag(
            deps.effectiveImports ?? [],
            deps.refImports ?? [],
            deps.isImportBlock,
          );
          if (tag === "gpu") {
            void triggerPrefetch(serverUrl, lastId, deps);
          }
        } catch (error) {
          provider.setError(String(error));
          console.debug("[looseleaf-dag] sync failed", error);
        }
      });
    };

    client.onProgress = (stage) => provider.setLoadingDetail(stage);
    client.onVariables = (vars) => provider.updateVariables(vars);
    // Surface the worker boot immediately (and its failure loudly) —
    // don't wait for the first edit to discover a dead analyzer.
    client.ensureReady().catch((error) => provider.setError(String(error)));

    const hookNotebook = () => {
      previous = {};
      previousCounts = {};
      const widget = tracker.currentWidget;
      if (widget?.model) {
        widget.model.contentChanged.connect(onChange);
        onChange();
      }
    };

    tracker.currentChanged.connect(hookNotebook);
    // The notebook may already be current before this plugin activates
    // (restore-order dependent — reproduced in real browsers where the
    // session restores faster than plugin activation); currentChanged
    // will never re-fire for it, so hook it explicitly.
    void app.restored.then(() => {
      if (tracker.currentWidget) {
        hookNotebook();
      }
    });
    // Execution completion updates executionCount → solid/dashed
    // edges must re-derive. contentChanged usually fires for the
    // count change too; this explicit hook makes it signal-order
    // independent (the version-counter dedup absorbs the duplicate).
    NotebookActions.executed.connect(() => onChange());

    // Debug surface (harmless in prod; used by headless verification).
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    (globalThis as any)._looseleaf_dag_debug = {
      provider,
      snapshot: () => snapshotCells(tracker),
    };
  },
};

export default plugin;
export { DaemonClient } from "./daemon-client";
export type { DagMinDepsResult, DagVariable } from "./daemon-client";
export * from "./speculation";
