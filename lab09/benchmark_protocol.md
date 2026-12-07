# Lab 9 — Benchmark Protocol

**Student:** Jishnu Krishna Menon (72987) · Vistula University · Machine Learning, Lab 9

This protocol was written **before** any Lab 9 measurement was collected. Every script in `lab09/src` follows it, and its numeric parameters live in `lab09/configs/config.yaml`. `src/benchmark_protocol.py` records the inspected environment (`results/hardware_environment.json`) and this protocol in machine-readable form (`results/benchmark_protocol.json`) before the experiments start.

The structure follows the benchmark components of Reddi, *Machine Learning Systems*, Chapter 12.4 (problem definition, dataset, model, metrics, harness, system specification, run rules, result interpretation). It adds the controlled conditions and sources of variation discussed in §12.9.

## 1. Objective (problem definition)

Measure, under controlled and repeatable conditions, how fast the trained Fashion-MNIST CNN performs **single-sample inference** on this laptop CPU:

- **latency percentiles** (p50, p95, p99) per sample, and
- **throughput** (images per second).

Then study how batch size, CPU thread count and the inference runtime (PyTorch vs ONNX Runtime) change these numbers. Supporting experiments: a roofline-style compute/memory classification and energy/carbon estimation.

## 2. System specification (hardware and software)

Inspected on this machine (not assumed):

| Item | Value |
|---|---|
| Computer | ASUS Vivobook Go E1504FA (laptop) |
| CPU | AMD Ryzen 5 7520U (Zen 2, "Mendocino"), x86-64 |
| Cores / threads | 4 physical cores / 8 logical threads (SMT) |
| Clocks (AMD) | 2.8 GHz base, up to 4.3 GHz boost; 15 W default TDP |
| Caches (AMD) | L2 2 MB, L3 4 MB |
| Memory | 15.3 GB LPDDR5, configured at 5500 MT/s (2 channels per AMD) |
| GPU | None usable for these experiments (integrated Radeon 610M is not used; no CUDA) |
| OS | Windows 11 (10.0.26200), "Balanced" power plan |
| Python | 3.11.8 (project `.venv`) |
| PyTorch | 2.3.1+cpu (CPU-only build, OpenMP backend, MKL + oneDNN) |
| NumPy / ONNX Runtime / CodeCarbon | 1.26.4 / 1.18.0 (CPUExecutionProvider) / 2.4.2 |

## 3. Model (model selection)

- **OversizedCNN**: the Fashion-MNIST CNN from Lab 7, i.e. the baseline model used in Labs 7 and 8.
  - Architecture: 3× Conv2d (32/64/128 filters, 3×3) with ReLU and max-pooling, adaptive average pooling to 4×4, then Linear 2048→448→10.
  - Size: 1,015,114 parameters; 8.37 M multiply-accumulates per image.
- **Trained weights:** `lab07/checkpoints/teacher_baseline.pth` (90.60% test accuracy). They are reused, not retrained.
- **ONNX version:** `lab08/exports/baseline.onnx`, opset 17. Lab 8 validated it with a maximum difference of 3.8e-6 from PyTorch. It has a fixed 28×28 input and a dynamic batch size, matching this workload.
- **Mode:** `model.eval()` with `torch.inference_mode()`, FP32, no quantization.

## 4. Dataset and input dimensions

- **Dataset:** Fashion-MNIST test set, the existing local copy in `data/` (no download).
- **Preprocessing** (identical for every runtime): `ToTensor()` then `Normalize(0.2860, 0.3530)`.
- **One sample:** tensor of shape `[1, 1, 28, 28]`, float32 (3,136 bytes).
- **Benchmark inputs:** real test images selected with `torch.randperm` (seed 42). They are loaded and preprocessed **before** timing, so disk I/O and preprocessing are excluded. The *same* images are fed in the *same* order to every runtime and configuration.

## 5. Metrics and definitions (evaluation metrics)

- **Latency:** wall-clock time of one forward pass (input tensor in memory → output logits), in milliseconds.
- **p50 / p95 / p99:** the 50th, 95th and 99th percentiles of the 100 measured latencies (NumPy linear interpolation).
  - p50 is the median, the typical request.
  - p95 is the time within which 95% of requests finish.
  - p99 describes the slow tail: 1 request in 100 is slower.
  - Mean and standard deviation are also reported, but never alone.
- **Throughput:** processed samples ÷ total inference time = `batch_size × repetitions / Σ(timed batch latencies)`, in images per second.
- **Speedup** (thread scaling): `T(1 thread) / T(n threads)`, using the median time per forward pass. Ideal linear speedup is `n`. Parallel efficiency is `speedup / n`.
- **Achieved FLOP/s** (matrix multiplication): `2·n³ / time`.
- **Achieved memory bandwidth** (element-wise add): `3·4·N / time` bytes per second: two FP32 inputs read and one FP32 output written, 4 bytes each.
- **Energy and carbon:** CodeCarbon estimates, in kWh and kg CO₂-eq.

## 6. Benchmark harness and measurement methodology

1. **Timer:** `time.perf_counter_ns()` (monotonic, nanosecond resolution) immediately before and after each call. Each sample is stored individually as raw data, not just as an average.
2. **Warm-up:** **10** iterations before every measured series, recorded separately and excluded from the statistics. They remove one-off costs: lazy initialisation, memory allocation, oneDNN/MKL kernel selection, and cold caches.
3. **Repetitions:** **100** timed iterations per configuration.
4. **Seed:** **42** for Python, NumPy and PyTorch, and for input selection.
5. **Threads:** unless an experiment varies them, PyTorch uses 4 intra-op threads (its default on this CPU, equal to the physical cores). ONNX Runtime is set to the same `intra_op_num_threads = 4`. Thread settings are restored after every experiment.
6. **Cold start** (Task 2): the first inference is measured in 5 fresh Python processes, because a cold start can only happen once per process.
7. **Independent runs** (Tasks 3 and 7): whole measurement series are repeated, as 3 trials for the batch sweep and 5 fresh-process runs per runtime for the runtime comparison. This measures run-to-run variation. PyTorch and ONNX Runtime runs are interleaved, so slow drift (temperature, background activity) affects both equally.
8. **Correctness check:** before the runtime comparison, the ONNX Runtime outputs are compared with PyTorch's (tolerance 1e-4), so both runtimes are known to compute the same function.

## 7. Run rules (controlled conditions)

- Close unnecessary applications (browser, chat, cloud sync, updates) before running.
- Keep the laptop **plugged into AC power** (laptops reduce CPU clocks on battery) and use the same Windows power plan ("Balanced") for all runs.
- Do not use the computer during measurements.
- Run the experiments one at a time, never in parallel.
- **Pre-flight check:** before every experiment the script records the AC power state, power plan, background CPU load over 2 s, the busiest background processes and the free RAM. It stores them in the result file. If AC power is off or background load exceeds 15%, a warning is logged and kept with the results; results are never silently discarded.
- Do not change the protocol parameters between runs; any deviation is documented in the report.

## 8. Sources of measurement variation

- **OS scheduling and interrupts:** other processes and drivers preempt the benchmark thread. These cause the slow tail (p99).
- **Dynamic frequency scaling (boost and thermal limits):** the 7520U runs between 2.8 and 4.3 GHz depending on temperature and the 15 W power limit. Long runs can heat the chip and slow down.
- **Cache and memory state:** a cold cache or TLB makes the first iterations slower. Other programs evict cached data.
- **Thread placement:** with SMT, two threads may share one physical core. OpenMP threads can migrate between cores.
- **Memory allocation:** the first allocation of a tensor size is slow; later ones reuse cached memory.
- **Python and runtime overhead:** a fixed per-call cost that dominates very small workloads (batch size 1).
- **Timer resolution:** about 100 ns, negligible compared with millisecond latencies.

## 9. Result interpretation rules

- Report percentiles (p50/p95/p99) and distributions (histograms), not a single run or the mean alone.
- Treat a difference between two configurations as real only if it is larger than the run-to-run variation measured with the same protocol: compare the spread of per-run medians, plus a Welch t-test on per-run medians.
- Do not claim a hardware roofline more precise than the published specifications allow. Peak values derived from specifications are labelled as estimates, with their sources.
- Energy and carbon figures are estimates from CodeCarbon, with stated assumptions.

## 10. Limitations of this protocol

- **One machine:** a consumer laptop, not an isolated benchmark server. Background Windows services cannot be fully stopped, and CPU frequency cannot be pinned.
- **Timing scope:** the measurements are end-to-end wall-clock times of a Python call. They include framework overhead, which is intended for deployment-style latency, but they do not isolate kernel time.
- **Energy:** cannot be measured directly. Windows provides no CPU power counters that CodeCarbon 2.4.2 can read on this AMD CPU, so it uses a constant-power estimate (see the report, Task 6).
- **Sample sizes:** 100 repetitions give a reliable p50 and p95. p99 rests on only one or two samples, so it is reported but interpreted with care.
