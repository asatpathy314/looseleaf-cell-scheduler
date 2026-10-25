/* JupyterLite server plugin: register the "Python (LooseLeaf GPU)"
 * kernel spec. Selecting it in the notebook UI routes every
 * execute_request to the LooseLeaf backend — no Pyodide kernel, no
 * browser-side execution.
 */

import type {
  JupyterFrontEnd,
  JupyterFrontEndPlugin,
} from "@jupyterlab/application";
import { PageConfig } from "@jupyterlab/coreutils";
// jupyterlite ≥0.8: kernel services live in @jupyterlite/services;
// kernel extensions are plain JupyterFrontEndPlugins.
import { IKernelSpecs } from "@jupyterlite/kernel";
import type { IKernel } from "@jupyterlite/kernel";

import { LooseLeafKernel } from "./kernel";

const plugin: JupyterFrontEndPlugin<void> = {
  id: "@looseleaf/jupyterlite-kernel:plugin",
  autoStart: true,
  requires: [IKernelSpecs],
  activate: (_app: JupyterFrontEnd, kernelspecs: IKernelSpecs) => {
    // Configured via jupyter-lite.json → jupyter-config-data →
    // looseleafServerUrl; defaults to same origin.
    const serverUrl = PageConfig.getOption("looseleafServerUrl") || "";

    kernelspecs.register({
      spec: {
        name: "looseleaf",
        display_name: "Python (LooseLeaf GPU)",
        language: "python",
        argv: [],
        resources: {},
      },
      create: async (options: IKernel.IOptions): Promise<IKernel> => {
        return new LooseLeafKernel({ ...options, serverUrl });
      },
    });
  },
};

export default plugin;
export { LooseLeafKernel } from "./kernel";
export { getDagBridge, setDagBridge } from "./dag-bridge";
export type { IDagBridge, RunDeps } from "./dag-bridge";
