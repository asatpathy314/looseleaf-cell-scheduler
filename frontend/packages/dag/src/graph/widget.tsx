/* Lumino wrapper hosting the React panel in the JupyterLab shell. */

import { ReactWidget } from "@jupyterlab/apputils";
import React from "react";

import { DagPanel } from "./panel";
import type { GraphDataProvider } from "./provider";

export class DagGraphWidget extends ReactWidget {
  constructor(
    private _provider: GraphDataProvider,
    private _onNavigate: (cellId: string) => void,
  ) {
    super();
    this.id = "looseleaf-dag-graph";
    this.title.label = "DAG";
    this.title.caption = "LooseLeaf dependency graph";
    this.addClass("ll-dag-widget");
  }

  protected render(): React.ReactElement {
    return (
      <DagPanel
        provider={this._provider}
        onNavigate={this._onNavigate}
      />
    );
  }
}
