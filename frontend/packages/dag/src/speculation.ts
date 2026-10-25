/* GPU / CPU classification for serverless cell routing.
 *
 * Direct port of frontend/src/core/dag/speculation.ts from the
 * LooseLeaf (marimo) repo — pure static classification over effective
 * imports, no model, no probability. The prefix list carries the
 * war stories from real workloads (timm, langchain, ...): missing a
 * prefix routes a CUDA cell to a driverless CPU container, so the
 * asymmetric-cost policy is "when in doubt, GPU".
 */

export type SpeculationTag = "cpu" | "gpu";

export interface MinImportEntry {
  module: string;
  definition: string;
  imported_symbol?: string | null;
  import_level?: number | null;
}

const GPU_IMPORT_PREFIXES = [
  "torch",
  "transformers",
  "diffusers",
  "accelerate",
  "peft",
  "trl",
  "bitsandbytes",
  "tensorflow",
  "jax",
  "cupy",
  "triton",
  "pytorch_lightning",
  "lightning",
  "torchvision",
  "torchaudio",
  "cudf",
  "cuml",
  "cugraph",
  "rapids",
  "pycuda",
  "numba.cuda",
  "mxnet",
  "paddle",
  "onnxruntime",
  "xgboost",
  "lightgbm",
  "catboost",
  "vllm",
  "sglang",
  "flash_attn",
  "xformers",
  "deepspeed",
  "unsloth",
  "flashinfer",
  "sentence_transformers",
  "langchain",
  "langchain_community",
  "timm",
  "open_clip",
  "segmentation_models_pytorch",
];

function isGpuImport(name: string | null | undefined): boolean {
  if (!name) {
    return false;
  }
  const normalized = name.trim();
  return GPU_IMPORT_PREFIXES.some(
    (prefix) => normalized === prefix || normalized.startsWith(`${prefix}.`),
  );
}

export function classifySpeculationTag(
  effectiveImports: MinImportEntry[] | null | undefined,
  refImports?: MinImportEntry[] | null,
  isImportBlock?: boolean,
): SpeculationTag {
  if (isImportBlock) {
    return "cpu";
  }
  // GPU evidence has two sources, and routing must honour both:
  //   - effectiveImports: packages the cell TOUCHES when it executes
  //     (execution-gated — a defined-but-uncalled function's body is
  //     excluded, so ``def chat(): model.generate(...)`` reads empty here).
  //   - refImports: packages needed to RESTORE the cell's refs. A cell
  //     that only *references* GPU-backed state (``model``, ``tokenizer``)
  //     has empty effectiveImports but non-empty refImports; without it,
  //     the cell routes to a driverless CPU worker and the restore of its
  //     GPU refs crashes ("no NVIDIA driver"). "When in doubt, GPU".
  const evidence = [...(effectiveImports ?? []), ...(refImports ?? [])];
  if (evidence.length === 0) {
    return "cpu";
  }
  return evidence.some(
    (entry) =>
      isGpuImport(entry.module) || isGpuImport(entry.imported_symbol),
  )
    ? "gpu"
    : "cpu";
}

/** Remove imported names from refs/defs so the restore path doesn't
 * try to unpickle them — warmup binds ref-driven imports separately. */
export function filterDepsForImports({
  refs,
  defs,
  minImports,
}: {
  refs: string[];
  defs: string[];
  minImports?: MinImportEntry[] | null;
}): { refs: string[]; defs: string[] } {
  if (!minImports || minImports.length === 0) {
    return { refs, defs };
  }
  const importNames = new Set(
    minImports
      .map((entry) => entry.definition)
      .filter((name): name is string => Boolean(name)),
  );
  if (importNames.size === 0) {
    return { refs, defs };
  }
  return {
    refs: refs.filter((name) => !importNames.has(name)),
    defs: defs.filter((name) => !importNames.has(name)),
  };
}
