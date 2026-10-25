/* Data feed for the graph panel: latest cell snapshot + variables
 * table + analyzer status, with a change signal. Written by the
 * extension's sync loop, read by the React panel. */

import { Signal } from "@lumino/signaling";

import type { CellInfo, GraphVariable } from "./elements";

export type AnalyzerStatus =
  | { state: "loading"; detail?: string }
  | { state: "ready" }
  | { state: "error"; message: string };

export class GraphDataProvider {
  private _cells: CellInfo[] = [];
  private _variables: GraphVariable[] = [];
  private _status: AnalyzerStatus = { state: "loading" };
  private _changed = new Signal<this, void>(this);

  get cells(): CellInfo[] {
    return this._cells;
  }

  get variables(): GraphVariable[] {
    return this._variables;
  }

  get status(): AnalyzerStatus {
    return this._status;
  }

  get changed(): Signal<this, void> {
    return this._changed;
  }

  updateCells(cells: CellInfo[]): void {
    this._cells = cells;
    this._changed.emit();
  }

  updateVariables(variables: GraphVariable[]): void {
    this._variables = variables;
    this._status = { state: "ready" };
    this._changed.emit();
  }

  setError(message: string): void {
    this._status = { state: "error", message };
    this._changed.emit();
  }

  setLoadingDetail(detail: string): void {
    if (this._status.state !== "ready") {
      this._status = { state: "loading", detail };
      this._changed.emit();
    }
  }
}
