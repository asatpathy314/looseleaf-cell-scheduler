/* Cross-plugin bridge between the kernel adapter and the DAG extension.
 *
 * The kernel lives in the JupyterLite server plugin space, the DAG
 * daemon in the JupyterLab frontend plugin space — different plugin
 * registries, same page. They meet through a window global, the same
 * pattern the marimo integration used (DagBridge.INSTANCE keyed on
 * window; see frontend/src/core/dag/bridge.ts in the LooseLeaf repo).
 *
 * The kernel receives only code in execute_request (no cell id), so
 * the bridge resolves deps *by code*: the DAG extension matches the
 * exact source against its last-synced cells, falling back to
 * analyzing the code as a transient cell. This is the browser-side
 * version of "the facade computes deps from the authoritative code in
 * the request" — it also removes the sync race useRunCells.ts had to
 * patch around.
 */

export interface RunDeps {
  refs?: string[];
  defs?: string[];
  ref_imports?: Array<Record<string, unknown>>;
  min_imports?: Array<Record<string, unknown>>;
  target?: "cpu" | "gpu";
}

export interface IDagBridge {
  /** Resolve speculation payload for this exact cell source. */
  depsForCode(code: string): Promise<RunDeps | null>;
  /** The kernel just finished executing this exact source with this
   * execution count. Called *before* the execute_reply is sent, so the
   * DAG's execution counts are current when the next cell's
   * depsForCode runs — under run-all the next request is built before
   * JupyterLab's model → contentChanged → sync round trip has landed,
   * and the last-executed-definer rule (03 §2) would otherwise route
   * the next cell as if this one had never run. */
  noteExecuted?(code: string, executionCount: number): Promise<void>;
}

const KEY = "_looseleaf_dag_bridge";

export function getDagBridge(): IDagBridge | null {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  return ((globalThis as any)[KEY] as IDagBridge) ?? null;
}

export function setDagBridge(bridge: IDagBridge): void {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  (globalThis as any)[KEY] = bridge;
}

/* Reverse channel: the kernel owns the LooseLeaf session id (minted on
 * kernel start); the DAG extension needs it to prefetch *before* any
 * cell has run. Same window-global pattern, separate key. */
const SESSION_KEY = "_looseleaf_session_id";

export function publishSessionId(sessionId: string | null): void {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  (globalThis as any)[SESSION_KEY] = sessionId;
}

export function getPublishedSessionId(): string | null {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  return ((globalThis as any)[SESSION_KEY] as string | undefined) ?? null;
}
