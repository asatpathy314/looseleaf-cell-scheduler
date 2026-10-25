/* DAG-only Web Worker — static analysis in Pyodide, no cell execution.
 *
 * Port of frontend/src/core/dag/{worker,bootstrap}.ts from the
 * LooseLeaf repo, with marimo's RPC stack replaced by a bare
 * {id, method, params} postMessage protocol and the marimo-wasm
 * daemon replaced by looseleaf_dag.NotebookDagDaemon.
 *
 * Configuration arrives in the "init" call:
 *   pyodideUrl — pyodide.js URL (CDN or self-hosted)
 *   wheels     — URLs of the marimo + looseleaf-dag wheels
 */

interface WorkerRequest {
  id: number;
  method: string;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  params: any;
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
declare function importScripts(...urls: string[]): void;
// eslint-disable-next-line @typescript-eslint/no-explicit-any
declare const loadPyodide: any;

// eslint-disable-next-line @typescript-eslint/no-explicit-any
let pyodide: any = null;

const BOOTSTRAP = `
import json
from looseleaf_dag import NotebookDagDaemon
_daemon = NotebookDagDaemon()
_last_cells = {}
_last_counts = {}

def _sync(payload_json):
    global _last_cells, _last_counts
    payload = json.loads(payload_json)
    _last_cells = dict(payload["cells"])
    _last_counts = dict(payload.get("executionCounts") or {})
    errors = _daemon.sync(
        payload["cells"], payload["runIds"], payload["deleteIds"],
        execution_counts=_last_counts,
    )
    return json.dumps({"errors": errors})

def _min_deps(payload_json):
    payload = json.loads(payload_json)
    return json.dumps(_daemon.get_min_deps(payload["cellIds"]))

def _variables(_payload_json):
    return json.dumps(_daemon.get_variables())

def _deps_for_code(payload_json):
    """Resolve deps by exact source match; fall back to a transient
    cell so ad-hoc code (kernel adapter path) still gets deps."""
    payload = json.loads(payload_json)
    code = payload["code"]
    for cell_id, source in _last_cells.items():
        if source == code:
            return json.dumps(_daemon.get_min_deps([cell_id])[cell_id])
    tid = "__ll_transient__"
    cells = dict(_last_cells)
    cells[tid] = code
    _daemon.sync(cells, [tid], [], execution_counts=_last_counts)
    try:
        return json.dumps(_daemon.get_min_deps([tid])[tid])
    finally:
        _daemon.sync(dict(_last_cells), [], [tid], execution_counts=_last_counts)
`;

function reportProgress(stage: string): void {
  // id-less notification; the client routes it to the status chip so
  // a stuck boot is diagnosable at a glance.
  (self as unknown as Worker).postMessage({ progress: stage });
}

async function init(params: {
  pyodideUrl: string;
  wheels: string[];
}): Promise<void> {
  reportProgress("fetching pyodide…");
  importScripts(params.pyodideUrl);
  reportProgress("starting pyodide…");
  pyodide = await loadPyodide();
  reportProgress("loading micropip…");
  await pyodide.loadPackage("micropip");
  const micropip = pyodide.pyimport("micropip");
  // looseleaf-dag is self-contained pure Python (analysis vendored;
  // no msgspec/narwhals/marimo). One small wheel, no dependency
  // resolution needed.
  reportProgress("installing analysis wheel…");
  for (const wheel of params.wheels) {
    await micropip.install.callKwargs([wheel], { deps: false });
  }
  reportProgress("starting daemon…");
  pyodide.runPython(BOOTSTRAP);
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
function callPy(fn: string, params: any): any {
  const py = pyodide.globals.get(fn);
  try {
    return JSON.parse(py(JSON.stringify(params)));
  } finally {
    py.destroy?.();
  }
}

// Push the current variable table as an id-less stream message — the
// marimo model (daemon emits a "variables" op; the panel subscribes),
// so the variables display is decoupled from the request/response calls.
// Emitted whenever the graph changes (after init and every sync). The
// panel updates on each push unconditionally, so a burst of syncs at
// notebook load can never leave it stale.
function emitVariables(): void {
  try {
    const vars = callPy("_variables", {});
    (self as unknown as Worker).postMessage({ variables: vars });
  } catch {
    // a transient analysis error must not kill the stream
  }
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const { id, method, params } = event.data;
  try {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    let result: any = null;
    switch (method) {
      case "init":
        await init(params);
        emitVariables();
        break;
      case "sync":
        result = callPy("_sync", params);
        emitVariables();
        break;
      case "minDeps":
        result = callPy("_min_deps", params);
        break;
      case "variables":
        result = callPy("_variables", params);
        break;
      case "depsForCode":
        result = callPy("_deps_for_code", params);
        break;
      default:
        throw new Error(`unknown method: ${method}`);
    }
    (self as unknown as Worker).postMessage({ id, result });
  } catch (error) {
    (self as unknown as Worker).postMessage({
      id,
      error: String(error),
    });
  }
};
