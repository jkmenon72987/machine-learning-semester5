# Lab 9: Benchmarking and Acceleration Concepts — Report

| | |
|---|---|
| Student name | Jishnu Krishna Menon |
| Student ID | 72987 |
| University | Vistula University |
| Course | Bachelor of Engineering in Artificial Intelligence |
| Subject | Machine Learning |
| Laboratory | Lab 9 – Benchmarking and Acceleration Concepts |

## 1. Introduction

A single timing number says very little about how fast a model really is. Latency changes from run to run, the first call is slower than later calls, and results depend on batch size, thread count, software runtime and the state of the hardware. Benchmarking means measuring these effects **under a fixed, written protocol**, so that results can be repeated and compared fairly (Reddi, Ch. 12).

This lab benchmarks the trained Fashion-MNIST CNN from earlier labs on a laptop CPU. It uses two simple kernels — matrix multiplication and element-wise addition — to show the difference between compute-bound and memory-bound work (Ch. 11), and it estimates the energy and carbon cost of training and inference (Ch. 18).

**How to read the numbers.** The report separates three kinds of value:

- **Measured:** times and accuracies taken directly from runs on this laptop. These make up most of the tables.
- **Derived estimates:** values calculated from measurements plus stated assumptions, such as CodeCarbon energy and CO₂.
- **Theoretical values:** values calculated from published specifications, such as the CPU's peak FLOP/s.

Estimates and theoretical values are always labelled.

## 2. Objectives

1. Write a controlled benchmark protocol before measuring (Task 1).
2. Report single-sample latency percentiles and cold-start effects (Task 2).
3. Measure throughput against batch size and find where it stops improving (Task 3).
4. Measure speedup against CPU thread count and compare it with ideal linear speedup (Task 4).
5. Classify matrix multiplication and element-wise addition as compute- or memory-bound with a roofline-style experiment (Task 5).
6. Estimate the energy and carbon of one training run and one inference run with CodeCarbon (Task 6).
7. Compare PyTorch and ONNX Runtime under the same protocol, and decide whether the difference is larger than run-to-run variation (Task 7).

## 3. Hardware and software environment

The values below were inspected on the machine (`results/hardware_environment.json`) or taken from AMD's product page.

| Item | Value |
|---|---|
| Computer, location | ASUS Vivobook Go E1504FA laptop, used in Warsaw, Poland. AC power, Windows "Balanced" power plan. |
| CPU | AMD Ryzen 5 7520U: Zen 2 ("Mendocino"), x86-64, TSMC 6 nm |
| Cores / threads | 4 physical cores / 8 logical threads (SMT) |
| Clock / TDP (AMD) | 2.8 GHz base, up to 4.3 GHz boost, 15 W default TDP |
| Cache (AMD) | L1 256 KB, L2 2 MB, L3 4 MB |
| Memory | 15.3 GB LPDDR5 at 5500 MT/s (AMD: 2 channels) |
| GPU | No CUDA GPU. The integrated Radeon 610M is not used. |
| OS | Windows 11, build 10.0.26200 (Python reports it as "Windows-10-10.0.26200") |
| Python | 3.11.8 (project `.venv`) |
| PyTorch | 2.3.1+cpu: CPU-only build, OpenMP backend, MKL and oneDNN, 4 intra-op threads by default |
| NumPy / ONNX Runtime | 1.26.4 / 1.18.0 (CPUExecutionProvider) |
| CodeCarbon | 2.4.2 (already installed; nothing new was installed) |

**Model under test:** `OversizedCNN`, the Fashion-MNIST CNN used as the baseline in Labs 7 and 8.
- **Architecture:** 3 convolution layers (32/64/128 filters), adaptive average pooling, then 2 linear layers.
- **Size and accuracy:** 1,015,114 parameters, 8.37 M multiply-accumulates per image, 90.60% test accuracy.
- **Weights:** the trained checkpoint `lab07/checkpoints/teacher_baseline.pth`, reused without retraining.
- **ONNX version:** the export `lab08/exports/baseline.onnx`, which Lab 8 validated against PyTorch.

## 4. Benchmark protocol (Task 1)

The full protocol is in [benchmark_protocol.md](benchmark_protocol.md). It was written and recorded before any measurement:
- `results/benchmark_protocol.json` stores the document's SHA-256 hash and the check `written_before_measurements: true`.
- The verification script confirms the document has not changed since.

It follows the benchmark components of Chapter 12.4:

| Ch. 12.4 component | How this lab satisfies it |
|---|---|
| Problem definition | Single-sample inference latency percentiles and throughput of the Fashion-MNIST CNN on a laptop CPU |
| Dataset | Fashion-MNIST test images chosen with seed 42, identical preprocessing (`ToTensor`, `Normalize(0.2860, 0.3530)`), loaded before timing |
| Model | Trained OversizedCNN, FP32, `eval()` + `inference_mode()`; the same weights in ONNX |
| Metrics | p50 / p95 / p99 latency (ms), throughput (images/s), speedup, FLOP/s, GB/s, kWh, kg CO₂-eq |
| Harness | `time.perf_counter_ns` around each call, **10 warm-up** iterations (excluded), **100 repetitions**, every raw sample saved, **seed 42** |
| System specification | `results/hardware_environment.json` (table above) |
| Run rules | Laptop plugged in, unnecessary applications closed, same power plan, no interaction, experiments one at a time, pre-flight check logged |
| Result interpretation | Percentiles and histograms, not single runs or means; differences judged against measured run-to-run variation; estimates labelled |

**Definitions.**
- **Latency:** wall-clock time of one forward pass, from input tensor to output logits.
- **p50:** the median; half of the runs are faster.
- **p95:** the time that 95% of runs stay under.
- **p99:** only 1 run in 100 is slower (tail latency).
- **Throughput:** images processed ÷ total inference time.

### 4.1 Initial run, review and protocol amendment

The experiments were first run once (the "initial run"). A technical review of that run found four problems:

1. **Background load was only checked before each experiment.** It was 5.5–12.1% of the machine. VS Code, Chrome, ChatGPT and the Claude desktop app were open, and nothing was measured *during* the experiments.
2. **The CPU clock varied and was not recorded.** In Task 7, per-run latencies were bimodal. For example, PyTorch at batch 32 took either about 10.3 ms or about 15.9 ms, a ratio of 1.54. The boost/base clock ratio is 4.3 / 2.8 = 1.54, which points to CPU clock state, but the clock was not recorded.
3. **The Task 7 test assumed normality.** The Welch t-test assumes normal data, which bimodal values are not.
4. **Wrong carbon region.** It was India (the laptop's Windows region setting) instead of Poland, where the experiments were run.

[benchmark_protocol_amendment_1.md](benchmark_protocol_amendment_1.md) documents the changes. The original protocol was not edited. The changes are:
- **Monitoring during each experiment:**
  - the effective CPU clock is sampled every second with Windows `typeperf` and saved to `results/monitor/`;
  - the CPU time used by every other process is recorded.
- **Task 7 statistics:** an exact Mann-Whitney U test on per-run medians is now the primary test (Section 11).
- **Carbon region:** CodeCarbon now uses Poland.
- **Peak-FLOP/s source:** a stronger source is used (Section 9).

The experiments (Tasks 2–7) were then **repeated** with the amended protocol. **The repeat is the primary result in this report.** The initial run is archived unchanged in `results/initial_run/` and compared in Section 12. Before the repeat, the user was asked to close the other applications and chose to keep them open. Their CPU use was therefore measured during every run and is reported below; it was not avoided.

### 4.2 Background activity during the repeat (measured)

| Experiment | Mean effective clock | Other processes (% of machine) | Largest background consumers (% of machine) |
|---|---|---|---|
| Task 2 latency | 3.50 GHz (3.98 GHz during the 100 measured calls) | 9.6% | Windows Defender `MsMpEng.exe` 3.5, `claude.exe` 1.5, VS Code 1.3, System 1.2 |
| Task 3 throughput | 3.90 GHz | 7.4% | `claude.exe` 2.5, `msedgewebview2.exe` 1.7, VS Code 1.2 |
| Task 4 threads | 3.91 GHz | 6.4% | VS Code 2.5, `claude.exe` 1.5, `msedgewebview2.exe` 1.0 |
| Task 5 roofline | 3.71 GHz | 9.8% | `claude.exe` 2.4, System 2.3, VS Code 2.0, `msedgewebview2.exe` 1.5 |
| Task 6 training / inference | 3.43 / 3.95 GHz | 11.7% / 12.2% | training: `claude.exe` 2.2, ChatGPT 2.1; inference: VS Code 5.9, `claude.exe` 3.4 |
| Task 7 runtimes | 3.67–3.86 GHz per run | 10.4% | `MsMpEng.exe` 2.7, `svchost.exe` 2.1, `claude.exe` 1.6, `msedgewebview2.exe` 1.2, VS Code 0.7 |

("% of machine" = CPU time ÷ (8 logical CPUs × duration). The pre-flight logs list per-process values as a percentage of one logical CPU, now also converted to a share of the machine. For example, `claude.exe (16%)` in the initial run was about 2% of the machine. `claude.exe` is the desktop application that ran the scripts; it could not be closed and is reported as recorded.)

**How background activity can influence the results.** Other programs used about 6–12% of the machine, roughly 0.5–1 logical CPU, while the benchmark used 4 threads. The machine had spare capacity, so background work mainly causes:
- **pre-emption and SMT sharing:** a background thread delays one of the 4 OpenMP threads, and every layer waits for the slowest thread;
- **cache pollution:** other programs evict the model's data from the shared 4 MB L3 cache.

These effects mainly lengthen the **tail** (p95/p99) and disturb **very short** measurement series. The evidence for this:
- Each batch-1 to batch-4 configuration in Task 3 lasts only about 0.1–0.25 s, and its throughput varied by up to ±35% between trials.
- Configurations lasting seconds varied by only ±2%.
- PyTorch's per-run median in Task 7 varied by only 1–5%.

The **CPU clock** had a much larger effect than background load: the initial and repeated runs differ by 1.35–1.5× (Section 12). **Assessment:** the medians and all qualitative conclusions are reliable and were reproduced. Absolute latencies are valid only for the recorded clock state, and tail percentiles carry extra uncertainty from background activity.

## 5. Methodology

| Task | Script | Procedure |
|---|---|---|
| 2 | `latency_benchmark.py` | Batch 1, 4 threads, 10 warm-up + 100 measured calls on 110 different test images. Cold start: 5 fresh Python processes, each timing its first 10 inferences. |
| 3 | `throughput_benchmark.py` | Batch sizes 1–128, 10 warm-up + 100 measured calls each; the whole sweep repeated 3 times. |
| 4 | `thread_scaling.py` | `torch.set_num_threads` = 1, 2, 4, 8 for batch 1 and batch 64, 10 + 100 calls each. The original setting (4) is restored and checked. |
| 5 | `roofline_experiment.py` | `torch.matmul` (n = 128…2048) and `torch.add` with a preallocated output (N = 16 K…67 M elements), 1 and 4 threads. Warm-up, then at least 10 repetitions and 0.5 s; median time used. |
| 6 | `energy_carbon.py` | CodeCarbon `OfflineEmissionsTracker` around one training run and one inference run (Section 10). |
| 7 | `pytorch_onnx_comparison.py` | Batch sizes 1/8/32/128, 10 + 100 calls each, 4 threads in both runtimes. 5 independent fresh-process runs per runtime, interleaved. |

## 6. Task 2 — Single-sample latency

**Results** (`results/latency_measurements.csv`, `results/latency_summary.json`; effective clock 3.98 GHz during the measured calls):

| Statistic (100 measured runs, batch 1, 4 threads) | Value |
|---|---|
| p50 (median) | **1.077 ms** |
| p95 | **1.513 ms** |
| p99 | **1.623 ms** |
| Mean ± standard deviation | 1.137 ± 0.177 ms |
| Min / max | 0.881 / 1.662 ms |
| Throughput (100 ÷ total time) | 879 images/s |

![Latency histogram and cold start](plots/latency_histogram.png)

**Distribution.** Most calls take 0.9–1.15 ms, and a second group lies around 1.3–1.45 ms. The tail reaches 1.66 ms: p95 is 40% above p50 and p99 is 51% above it. The mean (1.137 ms) is pulled above the median by this tail, which is why percentiles are reported instead of the mean alone. In the right-hand panel, the slow calls appear as short bursts (around inference numbers 19–21, 47–50, 59–62 and 77–78 on the plot's x-axis, which counts the 10 warm-up calls). This pattern fits short interruptions by other activity on the machine better than gradual heating.

**Cold-start effects.**

| Measurement | Value |
|---|---|
| First inference in a fresh process (5 processes) | 5.57, 4.92, 4.53, 5.20, 4.84 ms; median **4.92 ms = 4.6× steady p50** |
| Second inference in those processes | 1.00–1.51 ms, back to normal |
| First warm-up call in the protocol run | 4.77 ms = 4.4× p50; warm-up calls 2–10: 0.94–1.27 ms |
| Model loading (checkpoint into memory) | about 33 ms (median) |

**Why the first inference is slower.** On the first call PyTorch:
- allocates memory for every intermediate tensor;
- lets oneDNN/MKL select and prepare the convolution kernels for this input shape;
- starts the OpenMP thread pool;
- finds weights and code that are not yet in the CPU caches.

These are one-time costs, so the protocol discards 10 warm-up iterations. They matter in deployment: starting a new process per request would cost about 5 ms instead of 1 ms.

**Why repeated measurements vary.** Identical calls varied from 0.88 to 1.66 ms. The causes are:
- **Scheduling:** Windows pre-empts the benchmark threads for other processes (6–12% of the machine here).
- **Clock changes:** the effective clock changes with load and temperature; here it ranged from 3.0 to 4.0 GHz during the experiment.
- **Cache evictions:** other programs push the model's data out of the CPU caches.
- **Synchronisation:** all 4 threads must finish each layer before the next one starts.

## 7. Task 3 — Throughput versus batch size

Results are the mean of 3 independent trials (`results/throughput_results.csv`, `results/throughput_summary.json`). The effective clock was 3.77–4.05 GHz.

| Batch size | Throughput (images/s), mean (min–max) | Batch latency p50 (range of 3 trials) | Time per image | Gain vs previous size |
|---|---|---|---|---|
| 1 | 672 (500–927) | 0.99–1.29 ms | 1.49 ms | — |
| 2 | 1,100 (960–1,175) | 1.62–1.99 ms | 0.91 ms | +63.6% |
| 4 | 1,509 (1,138–1,719) | 2.26–2.75 ms | 0.66 ms | +37.2% |
| 8 | 2,317 (2,277–2,358) | 3.28–3.43 ms | 0.43 ms | +53.6% |
| 16 | 2,856 (2,812–2,887) | 5.52–5.66 ms | 0.35 ms | +23.3% |
| 32 | 3,019 (2,970–3,084) | 10.40–10.87 ms | 0.33 ms | **+5.7%** |
| 64 | 3,210 (3,180–3,259) | 19.83–20.47 ms | 0.31 ms | +6.3% |
| 128 | 3,286 (3,227–3,332) | 38.48–39.08 ms | 0.30 ms | +2.4% |

![Throughput vs batch size](plots/throughput_vs_batch_size.png)

**Where throughput stops improving.** I define "significant" as a gain of at least 10% when the batch size doubles. By that rule, throughput stops improving significantly after **batch size 16**: the next three doublings add only 5.7%, 6.3% and 2.4%. The total gain from batch 1 to 128 is 4.9×. In the initial run, at a lower clock, the plateau came one step later, after batch 32 (Section 12). The exact position of the "knee" therefore depends on machine state, but the shape of the curve does not.

**Trial-to-trial variation.** Batches 1–4 vary strongly between trials (batch 1: 500–927 images/s). Each of these configurations lasts only about 0.1–0.25 s, so a single interruption changes its total time. From batch 8 upward, trials agree within about ±2%.

**Why batching helps.**
- **Fixed per-call costs are shared.** Python dispatch, launching the thread pool, layer setup and reading the 4 MB of weights from memory happen once per call. With batch 1 these costs dominate; with batch 16 they are shared by 16 images.
- **Better use of the hardware.** Larger batches give each of the 4 threads more independent work and longer loops for the 256-bit vector units, so less time is lost to waiting and synchronisation.

**Why it stops improving.**
- **The cores are saturated.** Once all 4 cores are busy, extra images take proportionally longer: the time per batch roughly doubles each time the batch size doubles (10.6 → 20.2 → 38.8 ms).
- **Activations outgrow the cache.** The intermediate activations of a large batch exceed the 2 MB L2 and 4 MB L3 caches, so more data must come from main memory.
- **Latency grows.** Latency per batch grows from 1 ms to 39 ms, so large batches suit offline work, not interactive use.

## 8. Task 4 — CPU thread scaling

The thread counts were `[1, 2, 4, 8, max]`. The detected maximum is **8 logical CPUs**, which equals the listed value 8, so it was measured once (labelled "8 (max)") instead of twice. The laptop has 4 physical cores, so 8 threads means 2 SMT threads per core.

| Threads | Batch 1: p50 | Speedup | Efficiency | Batch 64: p50 | Speedup | Efficiency | Ideal | Clock (batch 64) |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.331 ms | 1.00× | 100% | 39.19 ms | 1.00× | 100% | 1× | 3.77 GHz |
| 2 | 1.317 ms | 1.01× | 51% | 24.67 ms | 1.59× | 79% | 2× | 4.00 GHz |
| 4 | 1.262 ms | **1.05×** | 26% | 19.67 ms | 1.99× | 50% | 4× | 3.99 GHz |
| 8 (max) | 1.358 ms | 0.98× | 12% | 18.56 ms | **2.11×** | 26% | 8× | 3.99 GHz |

- **Speedup** = median latency with 1 thread ÷ median latency with n threads.
- **Efficiency** = speedup ÷ n.
- **Thread setting:** the original setting (4) was restored and checked.
- **Clock:** batch-1 configurations are too short (about 0.15 s) for the 1-second clock sampling.

![Thread scaling](plots/thread_scaling_speedup.png)

**Results.** Actual speedup is far below the ideal linear speedup.
- **Batch 1:** extra threads give essentially **no** benefit: 1.05× at best, and 8 threads are slower than 1.
- **Batch 64:** speedup is better but strongly sub-linear: 1.99× at 4 threads (50% efficiency) and only 2.11× at 8.

More threads do not automatically mean better performance.

**Why actual speedup is below ideal.**
- **Thread overhead.** Waking threads, splitting work and joining results costs a few microseconds per layer. One 28×28 image needs only 8.4 M multiply-accumulates for the whole network, and at about 4 GHz a single core already finishes it in about 1.3 ms. The parallelisable part is small compared with the overhead.
- **Synchronisation and serial parts.** Every layer ends with a barrier, where all threads wait for the slowest one. Python dispatch, small layers and memory allocation run on one thread. By Amdahl's law, this serial fraction caps the speedup.
- **CPU core limitations (SMT).** Only 4 physical cores exist. Threads 5–8 share a core's FMA units and caches with another thread, so they add almost no compute: batch 64 gains only 6% from 4 to 8 threads.
- **Memory access.** All threads share the memory bus and the 4 MB L3 cache. Task 5 measured only about 16–19 GB/s from DRAM, which becomes a shared bottleneck when every core is busy.
- **Power and clock limits.** The single-thread run here averaged 3.77 GHz against about 4.0 GHz for the others, so in this run the clock did *not* favour 1 thread. In general, though, a 15 W laptop CPU cannot run all cores at maximum boost, which further limits multi-core scaling.
- **Parallel efficiency** therefore drops steadily: 79% → 50% → 26% for batch 64. For this model, **4 threads** (one per physical core, PyTorch's default) is the best choice for batched inference; for single images, the thread count hardly matters.

## 9. Task 5 — Roofline-style experiment

The effective clock during this experiment averaged 3.71 GHz (range 3.03–4.02 GHz).

### Part A — Matrix multiplication (FLOP/s = 2·n³ / time; measured)

| n | 1 thread: median time | 1 thread: GFLOP/s | 4 threads: median time | 4 threads: GFLOP/s | Arithmetic intensity (n/6 FLOP/byte) |
|---|---|---|---|---|---|
| 128 | 0.069 ms | 60.4 | 0.032 ms | 129.1 | 21.3 |
| 256 | 0.564 ms | 59.5 | 0.221 ms | **151.8** | 42.7 |
| 512 | 4.303 ms | 62.4 | 1.830 ms | 146.7 | 85.3 |
| 1024 | 38.94 ms | 55.1 | 17.63 ms | 121.8 | 170.7 |
| 2048 | 298.5 ms | 57.6 | 139.8 ms | 122.9 | 341.3 |

![Matrix multiplication performance](plots/roofline_matmul_performance.png)

### Part B — Element-wise addition (bandwidth = 3·4·N / time; measured)

The formula counts the bytes that `c = a + b` must move for N FP32 values:
- array `a` is read: 4N bytes;
- array `b` is read: 4N bytes;
- array `c` is written: 4N bytes;
- total: 12N bytes.

There is only one addition per element, so the arithmetic intensity is 1/12 ≈ 0.083 FLOP/byte.

| N (elements) | Data moved | 1 thread: time / bandwidth | 4 threads: time / bandwidth | Where the data lives |
|---|---|---|---|---|
| 16,384 | 0.19 MiB | 0.004 ms / 54.6 GB/s | 0.004 ms / 54.6 GB/s | L2 cache (call overhead dominates) |
| 262,144 | 3.0 MiB | 0.037 ms / 85.0 GB/s | 0.025 ms / **125.3 GB/s** | L3 cache (4 MB) |
| 4,194,304 | 48 MiB | 3.00 ms / 16.8 GB/s | 2.58 ms / 19.5 GB/s | main memory |
| 33,554,432 | 384 MiB | 25.6 ms / 15.7 GB/s | 21.3 ms / 18.9 GB/s | main memory |
| 67,108,864 | 768 MiB | 49.1 ms / 16.4 GB/s | 42.9 ms / 18.8 GB/s | main memory |

The two largest arrays move 384 and 768 MiB, about 100–190 times the 4 MB L3 cache, so they measure main-memory (DRAM) bandwidth. They stay well within the free RAM. The measured DRAM bandwidth is about **16–19 GB/s**, and the best large-array value, **18.9 GB/s**, is used as the memory roof. When the data fits in cache, the same addition reaches 125 GB/s.

![Memory bandwidth](plots/roofline_memory_bandwidth.png)

### Part C — CPU peak performance (theoretical estimate)

| Item | Value | Source |
|---|---|---|
| CPU, cores | AMD Ryzen 5 7520U, "Processor Architecture: Zen 2", 4 cores / 8 threads | AMD product page¹ |
| Clocks | Base 2.8 GHz, max boost up to 4.3 GHz | AMD product page¹ |
| Default TDP | 15 W | AMD product page¹ |
| Memory | LPDDR5-5500, 2 channels (bus width not stated) | AMD product page¹ |
| Zen 2 FP execution units | 4 FP/vector pipes; FP multiplication and FMA execute on 2 of them (P0, P1); execution units are 256 bits wide on Zen 2 | Agner Fog, *The microarchitecture of Intel, AMD and VIA CPUs*, ch. 22 "AMD Zen", §22.10, Table 22.1² |
| FP32 FLOPs per cycle per core | 32 (secondary confirmation) | Wikipedia, "FLOPS", table of FLOPs per cycle per core³ (citing AMD's Computex 2019 keynote) |
| **Published CPU peak FLOP/s** | **AMD publishes no such figure** | AMD product page¹ |

¹ https://www.amd.com/en/products/processors/laptop/ryzen/7000-series/amd-ryzen-5-7520u.html
² https://www.agner.org/optimize/microarchitecture.pdf
³ https://en.wikipedia.org/wiki/Floating_point_operations_per_second

**Derivation.** This is a **theoretical estimate**, not a published or measured value.
- One 256-bit FMA processes 256 / 32 = **8 FP32 values**.
- Each FMA counts as **2 FLOPs** (one multiply and one add).
- With **2 FMA pipes**, each core can do at most 2 × 8 × 2 = **32 FP32 FLOPs per cycle**.

| Theoretical FP32 peak | Value |
|---|---|
| 4 cores × 32 × 2.8 GHz (base) | **358 GFLOP/s**, used as the compute roof |
| 4 cores × 32 × 4.3 GHz (boost) | 550 GFLOP/s, an upper bound |
| 1 core × 32 × 4.3 GHz | 138 GFLOP/s |

**Assumptions.**
- **4 cores:** AMD lists 4 cores / 8 threads. SMT threads share their core's two FMA pipes, so they add no peak FLOPs; the 8 threads must not be counted.
- **Same FPU as other Zen 2 chips:** AMD gives the architecture as Zen 2. I assume the 7520U has the standard Zen 2 floating-point unit (2 × 256-bit FMA); no Mendocino-specific FPU documentation was found.
- **FMA instructions every cycle:** the peak is only possible if the code issues FMA instructions (AVX2 + FMA3) on both pipes in every cycle. Real kernels also spend cycles on loads, stores and control, so the peak is never reached.
- **Clock:** 2.8 GHz is used because it is the guaranteed base clock. The *measured* effective clock during this experiment averaged 3.71 GHz, which would give a higher ceiling (4 × 32 × 3.71 GHz ≈ 475 GFLOP/s). The clock under sustained all-core AVX2 load within 15 W was not fixed. The compute roof is therefore uncertain by roughly ±30%.
- **GPU figure excluded:** the "486 GFLOPS" listed for the 7520U in some tables belongs to its integrated Radeon 610M GPU, not the CPU, and is not used.
- **No peak memory bandwidth:** AMD does not state the memory bus width, so no theoretical bandwidth could be derived. The memory roof is the *measured* 18.9 GB/s.

### Part D — Roofline interpretation and classification

**Definitions.**
- **Compute-bound:** the workload does so many operations per byte of data that the arithmetic units limit performance. Faster memory would not help.
- **Memory-bound:** the workload does so few operations per byte that the processor waits for data. Faster arithmetic would not help.

The roofline model combines both limits: attainable performance = min(peak FLOP/s, bandwidth × arithmetic intensity). The **ridge point**, where the two roofs meet, is 358 GFLOP/s ÷ 18.9 GB/s ≈ **19 FLOP/byte**. It is approximate, because the compute roof is a theoretical estimate.

![Roofline chart](plots/roofline_chart.png)

| Workload (4 threads) | Arithmetic intensity | Achieved (measured) | Roof | Classification |
|---|---|---|---|---|
| matmul n = 128 | 21.3 FLOP/byte | 129.1 GFLOP/s | 358 (compute) | **compute-bound** (just right of the ridge) |
| matmul n = 256…2048 | 43–341 FLOP/byte | 122–152 GFLOP/s | 358 (compute) | **compute-bound** |
| element-wise add, DRAM sizes (48–768 MiB) | 0.083 FLOP/byte | 1.56–1.62 GFLOP/s | 1.58 (memory) | **memory-bound** (99–103% of the memory roof) |
| element-wise add, cache sizes (0.19–3 MiB) | 0.083 FLOP/byte | 4.6–10.4 GFLOP/s | above the DRAM roof | **memory-bound**, limited by cache bandwidth instead |

**Evidence for matrix multiplication (compute-bound).**
- **High arithmetic intensity:** n×n matmul needs 2n³ operations on only 3n² values, so every value loaded is reused n times.
- **Independent of data size:** achieved performance stays at 122–152 GFLOP/s (4 threads) and 55–62 GFLOP/s (1 thread) while the data grows from 0.19 MB to 48 MB.
- **Scales with cores:** 1 → 4 threads gives 2.1–2.6× more GFLOP/s.
- **Below the compute roof:**
  - the best 4-thread result, 152 GFLOP/s, is 42% of the 358 GFLOP/s estimate (28% of the boost-clock bound);
  - the best 1-thread result, 62 GFLOP/s, is 45% of the 138 GFLOP/s single-core bound.

Plausible reasons for the gap (not measured):
- all-core clocks below boost under the 15 W limit;
- overheads in the BLAS library (MKL is mainly tuned for Intel CPUs);
- the ideal "two FMAs every cycle" assumption.

**Evidence for element-wise addition (memory-bound).**
- **Very low intensity:** one addition per 12 bytes moved.
- **On the memory roof:** for arrays larger than the cache, achieved performance (about 1.6 GFLOP/s, 0.4% of the compute peak) sits on the measured bandwidth roof.
- **Threads barely help:** 4 threads give only 1.14–1.20× over 1 thread, because all cores share one memory bus.
- **Speed depends on data location:** the same addition runs 6.4× faster when its data fits in cache (125 vs 19.5 GB/s).

**Measurement note.** The teacher's formula counts 12N bytes. On x86, writing `c` usually also reads its cache lines first ("write-allocate"), so real DRAM traffic may be up to 16N bytes and the true bandwidth up to one third higher than reported. This does not change the classification.

**Link to the CNN.** Large convolution and linear layers behave like matrix multiplication (compute-bound). At batch 1, however, the CNN reaches only about 15.5 GFLOP/s (8.37 M MACs × 2 FLOP ÷ 1.077 ms), because small layers and per-call overhead dominate.

**Reproducibility.** The initial run gave almost the same values: best matmul 155 vs 152 GFLOP/s, DRAM bandwidth 18.9 GB/s in both, and the same classification.

## 10. Task 6 — Energy and carbon estimation

### Workloads

| | Training run | Inference run |
|---|---|---|
| Model | OversizedCNN trained from scratch (Lab 7 recipe) | Existing trained checkpoint `teacher_baseline.pth` |
| Data | Fashion-MNIST, 55,000-image training split (seed 42) | Full Fashion-MNIST test set, 10,000 images (preloaded) |
| Settings | 5 epochs, batch 128, Adam (lr 0.001), cross-entropy | batch 128, one pass, `inference_mode` |
| Hardware | AMD Ryzen 5 7520U, 4 PyTorch threads, CPU only | same |
| Check that the work really ran (measured) | test accuracy of the newly trained model: 90.45% | test accuracy: 90.60% |

The training run repeats the Lab 7 training recipe; it was not lengthened artificially. Its weights were evaluated but not saved. The training losses were identical in the initial run and the repeat, so the workload is deterministic. The 90.45% accuracy is close to Lab 7's 90.60% but not identical, because random-number usage and the order of multithreaded floating-point sums differ slightly.

### Configuration and assumptions

- **Tracker:** CodeCarbon 2.4.2 `OfflineEmissionsTracker`, `tracking_mode="machine"`, sampling every 1 s. No data is sent online. Raw log: `results/codecarbon_emissions.csv`.
- **Carbon region: Poland (`POL`), because the experiments were run in Warsaw.** CodeCarbon's carbon intensity for Poland is **633.2 g CO₂-eq/kWh**: a yearly national average for 2022 from Our World in Data, bundled with CodeCarbon. India (633.4 g/kWh) is shown only as a secondary comparison. It is the region configured in the laptop's Windows settings, which the initial run had used by mistake. The two values are almost identical, so the choice changes the CO₂ results by only 0.03%.
- **CPU power is assumed, not measured.**
  - CodeCarbon cannot read CPU power counters for this AMD CPU on Windows, and the Ryzen 5 7520U is not in its CPU database.
  - It therefore uses *constant mode*: CPU power = 50% of a TDP value, constant for the whole run, regardless of actual load.
  - TDP (thermal design power) is a cooling and power-limit rating from AMD, **not** a measurement of how much power the chip really drew.
  - Two trackers ran at the same time:
    - **primary:** `default_cpu_power = 15 W` (AMD's published TDP), giving an assumed 7.5 W;
    - **reference:** CodeCarbon's untuned fallback (generic 85 W TDP), giving an assumed 42.5 W. This is what CodeCarbon would report without the correction, and it illustrates the uncertainty.
- **RAM power is also assumed:** CodeCarbon's rule of thumb gives 5.73 W for 15.3 GB.

### Results

| | Training run | Inference run | Type |
|---|---|---|---|
| Duration | **345.7 s** (epochs 70.8, 78.5, 76.4, 60.6, 59.4 s) | **3.08 s** | measured |
| Mean effective CPU clock / background load | 3.43 GHz / 11.7% of machine | 3.95 GHz / 12.2% | measured |
| Assumed power (CPU + RAM), primary | 7.5 W + 5.73 W | 7.5 W + 5.73 W | assumed |
| Energy, primary | **1.270 Wh** (CPU 0.720 + RAM 0.550) | **0.0113 Wh** (CPU 0.0064 + RAM 0.0049) | estimate |
| CO₂-eq, primary (Poland, 633.2 g/kWh) | **0.804 g** | **0.0072 g** | estimate |
| CO₂-eq with India's intensity (comparison) | 0.804 g | 0.0072 g | estimate |
| Energy / CO₂-eq with CodeCarbon default (42.5 W CPU) | 4.631 Wh / 2.932 g | 0.0413 Wh / 0.0261 g | estimate |
| Energy per image (primary) | — | 0.0041 J | estimate |

![Energy training vs inference](plots/energy_training_vs_inference.png)

**Training vs inference.** One training run is estimated at about **112×** the energy of one pass over the 10,000-image test set; the same energy would classify about 1.1 million images. The initial run gave 139×, because its training took longer (408 s, at a lower clock). With constant assumed power, the ratio is simply the ratio of the two measured durations.

### Why these values are estimates

- **CPU energy is not measured.** Estimated energy = assumed power × measured time, so it ignores whether the CPU was busy, idle or throttled. Changing the TDP assumption alone changes the total by 3.6× (1.27 vs 4.63 Wh). A plug-in power meter or hardware energy counters (not readable here) would be needed for a direct measurement.
- **Measurement uncertainty.** RAM power is a rule of thumb. The screen, SSD, Wi-Fi, chipset, power-supply losses and battery charging are not included. The 3-second inference run is covered by only about three 1-second samples.
- **Background activity is included.** Tracking covers the whole machine, so the 11–12% background load measured during these runs is counted, and the model's own share cannot be separated from it.
- **Regional carbon intensity.** CO₂ = energy × average grid intensity. A yearly national average ignores hourly and seasonal changes in the electricity mix and the laptop's actual supply. In a grid with much hydro or nuclear power, the same energy would give far less CO₂.
- **Training vs inference impact** (Reddi §18.3.4). Training costs much more per run, but it happens once, while inference repeats for every request. After about 1.1 million classifications, inference has used as much energy as training. For widely used models, total inference energy can therefore exceed training energy, which is why efficient inference (Labs 7–8 and Task 7) matters for sustainability.

## 11. Task 7 — PyTorch versus ONNX Runtime

### Setup and verification of fairness

These points were checked directly in the raw files `results/pytorch_onnx_raw_latency.csv` and `results/pytorch_onnx_results.csv`:

- **Same model.** Both runtimes use the Lab 7 checkpoint (PyTorch) and its Lab 8 ONNX export. Before benchmarking, the ONNX input shape `[batch, 1, 28, 28]` was checked against the workload. On 64 test images the maximum output difference was 4.8e-6, within the 1e-4 tolerance, with 100% identical predictions.
- **Same inputs.** Both runtimes received the same preprocessed seed-42 test tensors, in the same order.
- **Same CPU environment.** Both used 4 threads: PyTorch intra-op threads, and ONNX Runtime `intra_op_num_threads = 4`, `inter_op = 1`, sequential execution mode, CPUExecutionProvider. The measured mean clock per run was 3.67–3.86 GHz for both runtimes.
- **Same warm-up and repetitions.** Each runtime, run and batch size (1, 8, 32, 128) had exactly 10 warm-up and 100 measured calls. This was verified by counting rows in the raw files of both attempts.
- **Interleaved.** There were 5 runs per runtime, each in a fresh Python process. The order alternated PT→ORT, ORT→PT, and so on, so slow changes in machine state affect both runtimes.
- **Percentiles.** p50/p95/p99 are NumPy linear-interpolation percentiles of the 100 measured samples of each run. The verification script recomputes every one of them from the raw samples.

### Results (repeat, primary)

Batch 1, all 500 measured samples per runtime (5 runs × 100):

| Runtime | p50 | p95 | p99 | Mean | Throughput (mean of 5 runs) |
|---|---|---|---|---|---|
| PyTorch 2.3.1 | **1.023 ms** | 1.330 ms | 1.538 ms | 1.060 ms | 944 images/s |
| ONNX Runtime 1.18.0 | **0.253 ms** | 0.488 ms | 0.624 ms | 0.257 ms | 4,066 images/s |

Each run, batch 1, with the measured mean clock during that run:

| Run | PyTorch p50 / p95 / p99 (ms) | clock | ONNX Runtime p50 / p95 / p99 (ms) | clock |
|---|---|---|---|---|
| 1 | 0.970 / 1.386 / 2.056 | 3.71 GHz | 0.271 / 0.369 / 0.513 | 3.67 GHz |
| 2 | 0.992 / 1.177 / 1.248 | 3.71 GHz | 0.261 / 0.361 / 0.440 | 3.68 GHz |
| 3 | 1.100 / 1.334 / 1.439 | 3.69 GHz | 0.158 / 0.448 / 0.624 | 3.86 GHz |
| 4 | 1.016 / 1.451 / 1.704 | 3.75 GHz | 0.269 / 0.583 / 0.730 | 3.68 GHz |
| 5 | 1.009 / 1.329 / 1.432 | 3.71 GHz | 0.147 / 0.340 / 0.546 | 3.67 GHz |

All batch sizes (per-run p50 latency of one batch):

| Batch | PyTorch p50: mean (range); CV | ORT p50: mean (range); CV | Per-pair ratios PT/ORT | Geometric-mean ratio | Mann-Whitney exact p | Welch p | Paired log-t p |
|---|---|---|---|---|---|---|---|
| 1 | 1.018 ms (0.970–1.100); 5% | 0.221 ms (0.148–0.271); 28% | 3.6–7.0 | **4.8×** | 0.0079 | < 0.0001 | 0.0005 |
| 8 | 3.260 ms (3.185–3.410); 3% | 1.055 ms (0.778–1.274); 23% | 2.5–4.2 | **3.2×** | 0.0079 | < 0.0001 | 0.0004 |
| 32 | 10.28 ms (10.05–10.42); 1% | 4.145 ms (3.647–4.418); 8% | 2.3–2.8 | **2.5×** | 0.0079 | < 0.0001 | < 0.0001 |
| 128 | 38.02 ms (36.99–38.71); 2% | 17.94 ms (16.47–19.52); 8% | 1.9–2.4 | **2.1×** | 0.0079 | < 0.0001 | 0.0001 |

Throughput (mean of 5 runs, images/s): batch 1: 944 → 4,066; batch 8: 2,313 → 7,443; batch 32: 3,108 → 8,146; batch 128: 3,382 → 7,269 (PyTorch → ONNX Runtime).

![PyTorch vs ONNX Runtime](plots/pytorch_vs_onnx.png)

### Statistical test: what was compared and whether it is appropriate

- **Observations.** The test compares the **5 per-run p50 values** of each runtime, one value per independent fresh process. The 100 samples *within* a run are **not** treated as independent: they share the machine state of that run (clock, background load) and are autocorrelated. Using the 500 pooled samples in a test would overstate the evidence, so the pooled percentiles above are only descriptive.
- **Primary test: exact two-sided Mann-Whitney U.**
  - It makes no normality assumption, which matters because the per-run values were bimodal in the initial run and ONNX Runtime's are bimodal again here.
  - With 5 vs 5 runs, the smallest possible p-value is 2/252 = **0.0079**, reached only when *every* run of one runtime is faster than *every* run of the other. That happened at all four batch sizes: U = 25, p = 0.0079.
  - So the claim "p < 0.01" rests on a formal rank test with this exact p-value. It does not rest on non-overlapping ranges, and the test cannot produce a smaller p with only 5 runs.
- **Secondary tests (for transparency).**
  - The **Welch t-test**, the original rule, gives p < 0.0001, but it assumes normally distributed per-run medians, which these bimodal data do not fully satisfy. Its very small p-values should not be read as stronger evidence.
  - A **paired t-test on log p50** of back-to-back runs, where each pair shares a similar machine state, gives p ≤ 0.0005.
- **Scope.** The tests show that, on this machine, under this protocol and in this session, ONNX Runtime was consistently faster than PyTorch. They do not generalise to other hardware, other models or other sessions.

### Interpretation

**ONNX Runtime was faster at every batch size, and the difference exceeds run-to-run variation.**
- **Size of the effect:** the smallest per-pair ratio was 1.9× (batch 128), and the geometric-mean ratio ranged from 4.8× at batch 1 to 2.1× at batch 128.
- **Where it comes from:** the advantage is largest at batch 1, where per-call overhead dominates. ONNX Runtime's first call was also much cheaper: 0.77–1.07 ms against 4.6–5.2 ms for PyTorch.
- **Plausible reasons (not profiled):** a lighter per-call path and ahead-of-time graph optimisation (operator fusion, pre-packed weights), compared with PyTorch's eager, Python-driven execution.
- **Large batches:** at batch 128, ONNX Runtime's throughput was lower than at batch 32 (7,269 vs 8,146 images/s), while PyTorch kept improving slightly.

**Run-to-run variation.**
- **PyTorch:** per-run medians were stable in the repeat (CV 1–5%), with a nearly constant clock (3.69–3.75 GHz).
- **ONNX Runtime:** medians were bimodal again. At batch 1, runs 3 and 5 took about 0.15 ms and runs 1, 2 and 4 about 0.27 ms.
  - The clock does **not** explain this: run 5 (fast) and run 4 (slow) both ran at about 3.67–3.68 GHz.
  - The cause was not identified. Thread placement or the behaviour of ONNX Runtime's spinning thread pool are possible explanations.
  - Because of this variation, the speedup should be quoted as a range (2–7× depending on batch size and run), not as one precise number.

**Both attempts of the initial run.**
- **Attempt 1:** measured all 10 runs but crashed while writing the summary file, because a NumPy boolean could not be saved as JSON. Its raw data is kept in `results/initial_run/task7_attempt1_incomplete/`.
- **Attempt 2:** completed. It is archived in `results/initial_run/`.
- **What they show:**
  - Both used the identical protocol: the same 10 + 100 calls, 4 threads and batch sizes, verified in the raw files.
  - Both found ONNX Runtime faster at every batch size, with complete separation of the 5 vs 5 runs and an exact Mann-Whitney p of 0.0079 at every batch size.
  - Geometric-mean ratios were 4.2/2.7/2.3/2.0× (attempt 1) and 3.5/2.3/2.0/2.0× (attempt 2) at batch 1/8/32/128.
  - Per-run variation was larger, consistent with the CPU switching between clock states. For example, PyTorch batch-32 medians clustered at about 10.3 or 15.9 ms.
- **Conclusion:** the direction and approximate size of the difference were reproduced in **three** independent series.

## 12. Initial run vs controlled repeat (reproducibility)

![Initial run vs repeat](plots/initial_vs_repeat.png)

| Quantity | Initial run (no clock monitoring) | Repeat (primary; clock about 3.7–4.0 GHz) | Reproduced? |
|---|---|---|---|
| Task 2 p50 / p95 / p99 | 1.456 / 1.978 / 2.190 ms | 1.077 / 1.513 / 1.623 ms | Shape yes; absolute values 24–26% lower |
| Task 2 cold start (first call ÷ p50) | 5.2× | 4.6× | yes |
| Task 3 throughput at batch 128 | 2,302 images/s | 3,286 images/s | Shape yes; values 1.4× higher |
| Task 3 plateau (< 10% gain) | after batch 32 | after batch 16 | approximately (one step earlier) |
| Task 4 best speedup, batch 1 / batch 64 | 1.35× / 2.76× | 1.05× / 2.11× | Sub-linear, saturating at about 4 threads: yes |
| Task 5 best matmul / DRAM bandwidth | 155 GFLOP/s / 18.9 GB/s | 152 GFLOP/s / 18.9 GB/s | yes (within 2%) |
| Task 6 training duration / energy (15 W) | 408 s / 1.50 Wh | 346 s / 1.27 Wh | Ratio to inference 139× vs 112× |
| Task 7 ORT faster at all batch sizes | yes, MWU p = 0.0079 each | yes, MWU p = 0.0079 each | yes |

**Interpretation.**
- **What was reproduced:** every qualitative conclusion — percentile shape, cold start, batching benefit, sub-linear thread scaling, compute- vs memory-bound classification, and ONNX Runtime faster than PyTorch.
- **What changed:** the absolute model latencies were 1.35–1.5× slower in the initial run. That factor matches the base/boost clock ratio (1.54), and the PyTorch medians from the initial run's "fast" runs (0.97–1.06 ms) match the repeat measured at about 3.7 GHz. This strongly suggests the initial run spent much of its time at a lower CPU clock. Because the clock was not recorded then, this remains an inference, not a measurement.
- **Why matmul and add did not change:** their results were almost identical in both runs, which suggests the Task 5 kernels ran at similar clocks both times.
- **Lesson:** on a laptop, the CPU's power management can change latency by about 1.5× between sessions. A benchmark must record the clock, or fix it, before absolute numbers can be compared.

## 13. Limitations

1. **One consumer laptop and uncontrolled clock.**
   - The CPU clock could not be fixed; the "Balanced" power plan was not changed, to avoid modifying system settings. The clock was *measured* in the repeat (3.0–4.05 GHz) but not in the initial run.
   - Absolute latencies are therefore valid only for the recorded clock state.
2. **Background applications.**
   - VS Code, Chrome, ChatGPT and the Claude desktop app stayed open; the user chose not to close them. Their load (6–12% of the machine) was measured, not removed.
   - Windows Defender (`MsMpEng.exe`) also ran during some experiments.
   - This mainly affects tail percentiles and very short configurations (Task 3 batches 1–4).
3. **Clock sampling resolution.** One sample per second cannot resolve configurations shorter than about 1 s, such as the batch-1 thread-scaling runs.
4. **Wall-clock timing.** Latencies include Python and framework overhead, which suits deployment-style latency but does not isolate kernel time. No profiler or hardware counters were used.
5. **p99 from 100 samples** is set by the one or two slowest calls, so it is less reliable than p50 and p95.
6. **Theoretical peak.** AMD publishes no CPU FLOP/s figure. The 358 GFLOP/s compute roof is derived from AMD's base clock and from Agner Fog's description of Zen 2 (2 × 256-bit FMA pipes), assuming the 7520U has the standard Zen 2 FPU. It is uncertain by roughly ±30% because the real all-core clock is unknown. No theoretical memory bandwidth could be derived. The ridge point (≈ 19 FLOP/byte) is therefore approximate; only the classification is robust.
7. **Bandwidth formula.** The teacher's 3·4·N counts 12N bytes; write-allocate may make real DRAM traffic up to 16N.
8. **Energy is not measured.** CodeCarbon's constant-power mode uses an assumed CPU power, so energy is proportional to duration. The two TDP assumptions differ by 3.6×. Peripherals and power-supply losses are excluded, and carbon intensity is a yearly national average.
9. **Task 7 statistics.** Five runs per runtime give a minimum exact p-value of 0.0079, and the result applies to this machine and session. The cause of ONNX Runtime's bimodal run-to-run behaviour was not identified.
10. **Protocol changes after seeing data.** Amendment 1 (monitoring, Mann-Whitney test, Poland) was introduced after the initial run had been analysed. This is disclosed, the original protocol is unchanged, and the initial data are archived and compared.
11. **Single model, FP32 only.** Quantized models (Lab 8) were not benchmarked here.

## 14. Conclusion

- **Protocol (Task 1).** A written protocol, recorded before measuring and following the Chapter 12.4 components, made the measurements repeatable. A documented amendment added clock and background monitoring after a review of the first run.
- **Latency (Task 2).** At a measured effective clock of about 4 GHz, single-sample latency was **p50 1.077 ms, p95 1.513 ms, p99 1.623 ms**. The tail is 40–51% above the median, so the average alone would hide it. The first inference in a new process costs about 4.6× more (median 4.9 ms) because of one-time initialisation.
- **Throughput (Task 3).** Throughput rises from 672 to 3,286 images/s and **stops improving significantly after batch 16**: further doublings add less than 10%, because the 4 cores are saturated. In the initial, slower run the knee came after batch 32.
- **Threads (Task 4).** Scaling is far below linear: about 1.0× for single images, and 2.0× (4 threads) to 2.1× (8 threads) for batch 64. Thread overhead, synchronisation, only 4 physical cores (SMT siblings share FMA units) and shared memory bandwidth explain the gap.
- **Roofline (Task 5).** Matrix multiplication reached up to 152 GFLOP/s, about 42% of a **theoretical** 358 GFLOP/s peak, and is **compute-bound**. Element-wise addition is **memory-bound** at a **measured** 16–19 GB/s from DRAM and runs 6.4× faster when its data fits in cache.
- **Energy (Task 6).** CodeCarbon **estimated** about 1.27 Wh / 0.80 g CO₂-eq (Poland) for a 5-epoch training run and 0.011 Wh / 0.007 g for classifying 10,000 images, about 112× apart. These estimates rest on an *assumed* 7.5 W CPU power; only the run durations were measured.
- **Runtimes (Task 7).** Under the same protocol, **ONNX Runtime was consistently faster than PyTorch**: 4.8× at batch 1 down to 2.1× at batch 128 (geometric means). Every ONNX Runtime run beat every PyTorch run at every batch size (exact Mann-Whitney p = 0.0079, the minimum possible with 5 vs 5 runs). The result was reproduced in three independent series, but the size of the speedup varies from run to run.

Overall, the lab shows that honest performance claims need a written protocol, distributions instead of single numbers, repeated independent runs, appropriate statistics, and a record of the conditions — especially the CPU clock, which on this laptop changed the results by about 1.5× between sessions.

## Reproducibility

- **Primary results:** every number in this report comes from the files in `results/`, produced by the scripts in `src/` (see [README.md](README.md)).
- **Archived initial run:** `results/initial_run/`.
- **Clock logs:** `results/monitor/`.
- **Verification:** `src/verify_lab09.py` recomputes the statistics from the raw measurements and writes `results/verification_report.json`.
