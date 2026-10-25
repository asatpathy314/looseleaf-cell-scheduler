/* LooseLeaf kernel adapter.
 *
 * Implements the JupyterLite kernel interface as a pure protocol
 * translator: execute_request → POST /api/run (SSE) → iopub. Nothing
 * executes in the browser; the "kernel" holds no interpreter — its
 * only state is the LooseLeaf session id binding this notebook to the
 * backend pool.
 *
 * This replaces two things from the marimo integration at once:
 *  - useRunCells' sendRun (frontend → backend hand-off), and
 *  - the dispatcher's CellOp synthesis (backend → frontend outputs;
 *    dispatcher.py:1584-1634) — the SSE→iopub mapping below is that
 *    translator, reshaped for the Jupyter protocol.
 */

import type { KernelMessage } from "@jupyterlab/services";
import { BaseKernel } from "@jupyterlite/kernel";
import type { IKernel } from "@jupyterlite/kernel";

import { readSse } from "./sse";
import { getDagBridge, publishSessionId } from "./dag-bridge";

export interface ILooseLeafKernelOptions extends IKernel.IOptions {
  /** Base URL of the looseleaf-jupyter-server (same origin default). */
  serverUrl?: string;
}

export class LooseLeafKernel extends BaseKernel implements IKernel {
  private _serverUrl: string;
  private _sessionId: Promise<string> | null = null;
  // Resolved id kept in a plain field: the pagehide handler must read
  // it synchronously (sendBeacon cannot await a promise mid-unload).
  private _resolvedSessionId: string | null = null;
  private _pingTimer: number | null = null;
  private _pagehide: (() => void) | null = null;

  constructor(options: ILooseLeafKernelOptions) {
    super(options);
    this._serverUrl = (options.serverUrl ?? "").replace(/\/$/, "");
    // Create the LooseLeaf session now, not on first run: edit-window
    // prefetch (the DAG extension) needs a session before any cell
    // executes. Failure here is retried by the first execute.
    void this._ensureSession().catch(() => undefined);
  }

  dispose(): void {
    if (this.isDisposed) {
      return;
    }
    this._teardownLiveness();
    const pending = this._sessionId;
    publishSessionId(null);
    if (pending !== null) {
      // Session end fan-out (backend releases workers / arena regions).
      void pending
        .then((id) =>
          fetch(this._url(`/api/sessions/${encodeURIComponent(id)}`), {
            method: "DELETE",
            keepalive: true,
          }),
        )
        .catch(() => undefined);
    }
    super.dispose();
  }

  /* Simple disconnect semantics (research prototype): closing the page
   * closes the session — computed state is wiped; the notebook file is
   * what persists. Two signals back the contract:
   *  - pagehide → sendBeacon POST /close (fires on close / navigate /
   *    refresh; a refresh mints a fresh session on reload anyway);
   *  - a 60s keepalive ping while the page is open, so the backend
   *    reaper's idle DDL means "page gone", never "user thinking".
   *    Hidden tabs keep pinging on purpose: an open tab is an open
   *    session. The reaper covers what the beacon can't (browser
   *    crash, network loss, laptop lid).
   */
  private _setupLiveness(id: string): void {
    this._resolvedSessionId = id;
    if (this._pagehide === null) {
      this._pagehide = () => {
        const sid = this._resolvedSessionId;
        if (sid === null) {
          return;
        }
        const url = this._url(
          `/api/sessions/${encodeURIComponent(sid)}/close`,
        );
        if (typeof navigator.sendBeacon === "function") {
          navigator.sendBeacon(url);
        } else {
          void fetch(url, { method: "POST", keepalive: true }).catch(
            () => undefined,
          );
        }
      };
      window.addEventListener("pagehide", this._pagehide);
      // Second chance on browsers that drop the pagehide beacon for a
      // tab close (observed with the service worker + cross-port
      // combination). close is idempotent server-side. Registering
      // unload also disables the back/forward cache, which is what we
      // want: a bfcache-restored page would wake up bound to a session
      // the beacon already closed.
      window.addEventListener("unload", this._pagehide);
    }
    if (this._pingTimer === null) {
      this._pingTimer = window.setInterval(() => {
        const sid = this._resolvedSessionId;
        if (sid === null) {
          return;
        }
        void fetch(
          this._url(`/api/sessions/${encodeURIComponent(sid)}/ping`),
          { method: "POST" },
        ).catch(() => undefined);
      }, 60_000);
    }
  }

  private _teardownLiveness(): void {
    if (this._pingTimer !== null) {
      window.clearInterval(this._pingTimer);
      this._pingTimer = null;
    }
    if (this._pagehide !== null) {
      window.removeEventListener("pagehide", this._pagehide);
      window.removeEventListener("unload", this._pagehide);
      this._pagehide = null;
    }
    this._resolvedSessionId = null;
  }

  private _url(path: string): string {
    return `${this._serverUrl}${path}`;
  }

  private async _ensureSession(): Promise<string> {
    if (this._sessionId === null) {
      this._sessionId = (async () => {
        const resp = await fetch(this._url("/api/sessions"), {
          method: "POST",
        });
        if (!resp.ok) {
          this._sessionId = null;
          throw new Error(`session create failed: ${resp.status}`);
        }
        const body = (await resp.json()) as { session_id: string };
        publishSessionId(body.session_id);
        this._setupLiveness(body.session_id);
        return body.session_id;
      })();
    }
    return this._sessionId;
  }

  async kernelInfoRequest(): Promise<
    KernelMessage.IInfoReplyMsg["content"]
  > {
    return {
      status: "ok",
      protocol_version: "5.3",
      implementation: "looseleaf",
      implementation_version: "0.1.0",
      language_info: {
        name: "python",
        version: "3.10",
        mimetype: "text/x-python",
        file_extension: ".py",
        pygments_lexer: "ipython3",
        codemirror_mode: { name: "python", version: 3 },
        nbconvert_exporter: "python",
      },
      banner: "Python (LooseLeaf GPU) — serverless execution",
      help_links: [],
    };
  }

  async executeRequest(
    content: KernelMessage.IExecuteRequestMsg["content"],
  ): Promise<KernelMessage.IExecuteReplyMsg["content"]> {
    const sessionId = await this._ensureSession();
    const code = content.code;

    // Ask the DAG bridge (if the extension is active) for this cell's
    // speculation payload: refs/defs/refImports/minImports/target.
    // Best-effort — a run without deps degrades to backend lazy-fetch.
    let deps: import("./dag-bridge").RunDeps = {};
    try {
      const bridge = getDagBridge();
      if (bridge) {
        deps = (await bridge.depsForCode(code)) ?? {};
      }
    } catch {
      // speculation data is optional by contract
    }

    let executionCount = this.executionCount;
    let status: "ok" | "error" = "ok";
    let errorContent = {
      ename: "Error",
      evalue: "unknown",
      traceback: [] as string[],
    };

    const resp = await fetch(this._url("/api/run"), {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        session_id: sessionId,
        cell_id: null,
        code,
        ...deps,
      }),
    });
    if (!resp.ok) {
      const evalue = `LooseLeaf run failed: HTTP ${resp.status}`;
      this.publishExecuteError({
        ename: "RuntimeError",
        evalue,
        traceback: [evalue],
      });
      return {
        status: "error",
        execution_count: executionCount,
        ename: "RuntimeError",
        evalue,
        traceback: [evalue],
      };
    }

    for await (const { event, data } of readSse(resp)) {
      switch (event) {
        case "status":
          // busy/idle around the handler is managed by BaseKernel.
          break;
        case "stream":
          this.stream({
            name: data.name as "stdout" | "stderr",
            text: data.text as string,
          });
          break;
        case "execute_result":
          // The backend's IPython shell numbers executions; a null count
          // (legacy GPU path until the executor swap) keeps ours.
          if (typeof data.execution_count === "number") {
            executionCount = data.execution_count;
          }
          this.publishExecuteResult({
            execution_count: executionCount,
            data: data.data,
            metadata: data.metadata ?? {},
          });
          break;
        case "display_data": {
          const content = {
            data: data.data,
            metadata: data.metadata ?? {},
            transient: data.transient ?? {},
          };
          if (data.update) {
            this.updateDisplayData(content);
          } else {
            this.displayData(content);
          }
          break;
        }
        case "clear_output":
          this.clearOutput({ wait: Boolean(data.wait) });
          break;
        case "error":
          status = "error";
          errorContent = {
            ename: data.ename as string,
            evalue: data.evalue as string,
            traceback: (data.traceback as string[]) ?? [],
          };
          this.publishExecuteError(errorContent);
          break;
        case "done":
          break;
      }
    }

    // Let the DAG learn this execution before the reply goes out (see
    // IDagBridge.noteExecuted). Awaited so ordering with the next
    // request's depsForCode is guaranteed; failures are non-fatal.
    try {
      await getDagBridge()?.noteExecuted?.(code, executionCount);
    } catch {
      // routing freshness is best-effort; the run itself is done
    }

    if (status === "error") {
      return {
        status: "error",
        execution_count: executionCount,
        ...errorContent,
      };
    }
    return {
      status: "ok",
      execution_count: executionCount,
      user_expressions: {},
    };
  }

  // ── Not-yet-supported protocol surface ────────────────────────────
  // Completion/inspection need a live namespace; PORTING.md tracks the
  // warm-CPU-worker routing plan. Empty replies keep the UI functional.

  async completeRequest(
    content: KernelMessage.ICompleteRequestMsg["content"],
  ): Promise<KernelMessage.ICompleteReplyMsg["content"]> {
    const empty = {
      status: "ok" as const,
      matches: [] as string[],
      cursor_start: content.cursor_pos,
      cursor_end: content.cursor_pos,
      metadata: {},
    };
    try {
      const sessionId = await this._ensureSession();
      const resp = await fetch(this._url("/api/complete"), {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          session_id: sessionId,
          code: content.code,
          cursor_pos: content.cursor_pos,
        }),
      });
      if (!resp.ok) {
        return empty;
      }
      const r = (await resp.json()) as {
        matches?: string[];
        cursor_start?: number;
        cursor_end?: number;
      };
      return {
        status: "ok",
        matches: r.matches ?? [],
        cursor_start: r.cursor_start ?? content.cursor_pos,
        cursor_end: r.cursor_end ?? content.cursor_pos,
        metadata: {},
      };
    } catch {
      return empty;
    }
  }

  async inspectRequest(
    content: KernelMessage.IInspectRequestMsg["content"],
  ): Promise<KernelMessage.IInspectReplyMsg["content"]> {
    const empty = {
      status: "ok" as const,
      found: false,
      data: {},
      metadata: {},
    };
    try {
      const sessionId = await this._ensureSession();
      const resp = await fetch(this._url("/api/inspect"), {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          session_id: sessionId,
          code: content.code,
          cursor_pos: content.cursor_pos,
          detail_level: content.detail_level ?? 0,
        }),
      });
      if (!resp.ok) {
        return empty;
      }
      const r = (await resp.json()) as { found?: boolean; data?: unknown };
      return {
        status: "ok",
        found: Boolean(r.found),
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        data: (r.data ?? {}) as any,
        metadata: {},
      };
    } catch {
      return empty;
    }
  }

  async isCompleteRequest(
    _content: KernelMessage.IIsCompleteRequestMsg["content"],
  ): Promise<KernelMessage.IIsCompleteReplyMsg["content"]> {
    return { status: "complete" };
  }

  async commInfoRequest(
    _content: KernelMessage.ICommInfoRequestMsg["content"],
  ): Promise<KernelMessage.ICommInfoReplyMsg["content"]> {
    return { status: "ok", comms: {} };
  }

  inputReply(
    _content: KernelMessage.IInputReplyMsg["content"],
  ): void {
    // stdin is not part of the v1 contract
  }

  async commOpen(_msg: KernelMessage.ICommOpenMsg): Promise<void> {
    // ipywidgets/comms: out of scope for v1 (stateless workers)
  }

  async commMsg(_msg: KernelMessage.ICommMsgMsg): Promise<void> {
    // see commOpen
  }

  async commClose(_msg: KernelMessage.ICommCloseMsg): Promise<void> {
    // see commOpen
  }
}
