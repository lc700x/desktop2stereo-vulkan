# Runtime And Quantization Acceptance Matrix

The acceptance runner is `scripts/benchmark/run_runtime_acceptance_matrix.py`.
It is intentionally fail-closed: a missing engine, unsupported precision, CPU
fallback, silent resolution change, non-finite depth, zero-valued depth, or a
runtime cell without presentation evidence remains a failed row.

## Qualification protocol

- Models and test resolutions:
  - `DepthPro2-L`: 512
  - `Distill-Any-Depth-Large`: 512
  - `FlashDepth-L`: 512
  - `DA3MONO-LARGE`: 504
  - `DA3-LARGE`: 504
- NVIDIA candidates: FP16, FP8, INT8, NVFP4, INT4.
- AMD candidates: FP16, FP8, INT8, INT4.
- MXFP4 is excluded on both vendors because the runtime does not provide a
  validated execution path.
- Each benchmark cell uses a 10-second warmup, a 90-second steady-state
  measurement, and two independent repeats. Repeat aggregation uses the lower
  throughput and the worse latency percentiles.
- The production gate requires finite/nonzero output, GPU-only execution,
  requested-precision proof, Spearman >= 0.98, normalized MAE <= 0.05,
  boundary F1 >= 0.85, at least 1.10x FP16 FPS, and P95 latency no worse than
  1.05x FP16.
- The winner is the fastest passing quantized mode. FP16 remains the fallback
  selection when no quantized mode passes.

## Runtime matrix

For each model, the runner exercises FP16 and the selected winner through:

- Local Viewer;
- OpenXR Simulator (local runtime only);
- Moonlight loopback client;
- RTMP loopback decoder.

The OpenXR interaction sweep additionally exercises menu opening, environment
selection, screen navigation, curved-screen controls, depth controls, panel
placement, keyboard controls, and screen resize/placement behavior.

## Run

```text
src/python3_cuda/python.exe scripts/benchmark/run_runtime_acceptance_matrix.py \
  --nvidia-python src/python3_cuda/python.exe \
  --amd-python src/python3/python.exe \
  --openxr-runtime .scratch/openxr-simulator-1.7.1/openxr_simulator.json \
  --download
```

Use `--skip-benchmark` to exercise only runtime cells from an existing
precision selection, or `--skip-runtime` to produce a precision-only report.
Generated logs, temporary media, and runtime scratch data live under the
output `.work` directory and are removed unless `--keep-work` is supplied.

## Outputs

- `acceptance_matrix.json`: protocol, selected precisions, runtime cells, and
  fail-closed findings.
- `report.md`: human-readable FPS, latency, quality, validity, and depth-map
  evidence.
- `precision/report.md` and `precision/precision_selection.json`: the
  TensorRT/MIGraphX qualification details and winner selection.
- Depth maps remain under the platform/model/resolution visual directories.

The runner never substitutes an unmeasured precision, a CPU provider, or a
different depth resolution. A model whose weights or artifacts are unavailable
is reported as unavailable rather than being counted as passing.

After a completed matrix run, point the GUI/runtime at the generated exact
validation profile:

```text
D2S_PRECISION_VALIDATION_FILE=<output>/precision/gpu_precision_validation.json
```

The Precision dropdown remains capability-driven and will expose only modes
whose exact GPU, runtime, model, and resolution record passed the production
gate. Keep the previous profile when running only a partial model subset.
