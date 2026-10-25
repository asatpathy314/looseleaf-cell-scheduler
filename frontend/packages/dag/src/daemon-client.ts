/* Main-thread client for the DAG worker.
 *
 * Counterpart of frontend/src/core/dag/bridge.ts (DagBridge) with the
 * rpc-anywhere dependency replaced by a bare id-correlated
 * postMessage protocol.
 */

import type { MinImportEntry } from "./speculation";

export interface DagMinDepsResult {
  minVars: string[];
  minImports: MinImportEntry[];
  refImports: MinImportEntry[];
  effectiveImports: MinImportEntry[];
  defs: string[];
  isImportBlock: boolean;
}

export interface DagVariable {
  name: string;
  declaredBy: string[];
  usedBy: string[];
  isImport?: boolean;
}

interface Pending {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  resolve: (value: any) => void;
  reject: (reason: Error) => void;
}

export class DaemonClient {
  private _worker: Worker;
  private _nextId = 1;
  private _pending = new Map<number, Pending>();
  private _ready: Promise<void> | null = null;

  /** Boot-stage callback for the status chip. */
  onProgress: ((stage: string) => void) | null = null;

  /** Push channel: the worker emits the variable table on every graph
   * change (marimo's "variables" op stream). Decoupled from the
   * request/response calls so the panel is never left stale by a burst
   * of syncs superseding each other. */
  onVariables: ((vars: DagVariable[]) => void) | null = null;

  constructor(
    private _options: { pyodideUrl: string; wheels: string[] },
  ) {
    this._worker = new Worker(new URL("./worker.js", import.meta.url));
    this._worker.onmessage = (event) => {
      const { id, result, error, progress, variables } = event.data;
      if (progress !== undefined) {
        this.onProgress?.(progress as string);
        return;
      }
      if (variables !== undefined) {
        this.onVariables?.(variables as DagVariable[]);
        return;
      }
      const pending = this._pending.get(id);
      if (!pending) {
        return;
      }
      this._pending.delete(id);
      if (error) {
        pending.reject(new Error(error));
      } else {
        pending.resolve(result);
      }
    };
  }

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private _call(method: string, params: any): Promise<any> {
    const id = this._nextId++;
    return new Promise((resolve, reject) => {
      this._pending.set(id, { resolve, reject });
      this._worker.postMessage({ id, method, params });
    });
  }

  ensureReady(): Promise<void> {
    if (this._ready === null) {
      this._ready = this._call("init", this._options).catch((error) => {
        this._ready = null;
        throw error;
      });
    }
    return this._ready;
  }

  async sync(
    cells: Record<string, string>,
    runIds: string[],
    deleteIds: string[],
    executionCounts: Record<string, number | null> = {},
  ): Promise<{ errors: Record<string, string> }> {
    await this.ensureReady();
    return this._call("sync", { cells, runIds, deleteIds, executionCounts });
  }

  async minDeps(
    cellIds: string[],
  ): Promise<Record<string, DagMinDepsResult>> {
    await this.ensureReady();
    return this._call("minDeps", { cellIds });
  }


  async depsForCode(code: string): Promise<DagMinDepsResult> {
    await this.ensureReady();
    return this._call("depsForCode", { code });
  }
}
