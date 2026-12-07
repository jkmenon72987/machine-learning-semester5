# Lab 9 — Benchmarking and Acceleration Concepts

**Student:** Jishnu Krishna Menon (72987) · Vistula University · B.Eng. Artificial Intelligence · Machine Learning

## Objectives

1. Write a controlled benchmark protocol **before** measuring (single-sample inference of the Fashion-MNIST CNN, warm-up 10, repetitions 100, seed 42, Chapter 12.4 checklist).
2. Measure single-sample latency percentiles (p50, p95, p99), plot a histogram, identify cold-start effects.
3. Plot throughput against batch size `[1, 2, 4, 8, 16, 32, 64, 128]` and find where it stops improving.
4. Vary CPU threads `[1, 2, 4, 8, max]` and compare speedup with ideal linear speedup.
5. Roofline-style experiment: matmul FLOP/s (`2n³/time`), element-wise add bandwidth (`3·4·N/time`), published CPU peak, compute- vs memory-bound classification.
6. Estimate energy and carbon of one training run and one inference run with CodeCarbon.
7. Compare PyTorch and ONNX Runtime under the same protocol, and check whether the difference exceeds run-to-run variation.

The protocol is [benchmark_protocol.md](benchmark_protocol.md), with documented changes for the controlled repeat in [benchmark_protocol_amendment_1.md](benchmark_protocol_amendment_1.md). The full write-up with results is [report.md](report.md).

## Folder structure

```
lab09/
├── benchmark_protocol.md          Task 1: written protocol (recorded before measurements)
├── benchmark_protocol_amendment_1.md  changes for the controlled repeat (monitoring, statistics, region)
├── configs/config.yaml            all protocol and experiment parameters
├── src/
│   ├── common.py                  shared model/data loading, timing, statistics, pre-flight check
│   ├── benchmark_protocol.py      Task 1: records environment + protocol
│   ├── latency_benchmark.py       Task 2
│   ├── throughput_benchmark.py    Task 3
│   ├── thread_scaling.py          Task 4
│   ├── roofline_experiment.py     Task 5
│   ├── energy_carbon.py           Task 6
│   ├── pytorch_onnx_comparison.py Task 7
│   ├── generate_plots.py          all figures
│   └── verify_lab09.py            final verification
├── results/                       raw measurements (CSV) and summaries (JSON) of the controlled repeat
│   ├── monitor/                   effective CPU clock, sampled every second during each experiment
│   └── initial_run/               archived first run (and the incomplete first Task 7 attempt)
├── plots/                         PNG figures
├── report.md
└── README.md
```

## Environment

- Windows 11, ASUS Vivobook Go E1504FA, AMD Ryzen 5 7520U (4 cores / 8 threads), 15.3 GB LPDDR5, CPU only (no CUDA)
- Python 3.11.8 in the project `.venv`
- torch 2.3.1+cpu, torchvision 0.18.1, numpy 1.26.4, onnx 1.16.1, onnxruntime 1.18.0, codecarbon 2.4.2, psutil 5.9.8, scipy 1.13.1, pandas, matplotlib, PyYAML

All of these are already pinned in the root `requirements.txt`; nothing new was installed for Lab 9.

```powershell
.\.venv\Scripts\Activate.ps1
```

```powershell
pip install -r requirements.txt
```

## Inputs reused (nothing retrained for benchmarking)

| Input | Path |
|---|---|
| Fashion-MNIST (local copy, git-ignored) | `data/FashionMNIST/raw` |
| Trained CNN (OversizedCNN, Lab 7 baseline) | `lab07/checkpoints/teacher_baseline.pth` |
| Architecture | `lab07/src/models.py` (imported) |
| ONNX export (validated in Lab 8) | `lab08/exports/baseline.onnx` |

## How to run (from the project root, in this order)

Before running, follow the protocol: plug in the laptop, close other applications, and do not use the computer while the scripts run. Run the scripts one at a time.

```powershell
.\.venv\Scripts\python.exe lab09\src\benchmark_protocol.py
```

```powershell
.\.venv\Scripts\python.exe lab09\src\latency_benchmark.py
```

```powershell
.\.venv\Scripts\python.exe lab09\src\throughput_benchmark.py
```

```powershell
.\.venv\Scripts\python.exe lab09\src\thread_scaling.py
```

```powershell
.\.venv\Scripts\python.exe lab09\src\roofline_experiment.py
```

```powershell
.\.venv\Scripts\python.exe lab09\src\energy_carbon.py
```

```powershell
.\.venv\Scripts\python.exe lab09\src\pytorch_onnx_comparison.py
```

```powershell
.\.venv\Scripts\python.exe lab09\src\generate_plots.py
```

```powershell
.\.venv\Scripts\python.exe lab09\src\verify_lab09.py
```

Approximate run times on this laptop: Task 6 takes about 6–7 minutes (5 training epochs). Every other script takes under 2 minutes.

`benchmark_protocol.py` records whether any measurement files already exist. Re-running it after the experiments will therefore (correctly) report that the protocol was *not* written first. Run it first on a clean `results/` folder.

## Where results are saved

| Task | Raw data | Summary | Plot |
|---|---|---|---|
| 1 | `results/hardware_environment.json` | `results/benchmark_protocol.json` | — |
| 2 | `results/latency_measurements.csv`, `latency_cold_start.csv` | `results/latency_summary.json` | `plots/latency_histogram.png` |
| 3 | `results/throughput_results.csv` | `results/throughput_summary.json` | `plots/throughput_vs_batch_size.png` |
| 4 | `results/thread_scaling_results.csv` | `results/thread_scaling_summary.json` | `plots/thread_scaling_speedup.png` |
| 5 | `results/roofline_results.csv` | `results/roofline_summary.json` | `plots/roofline_matmul_performance.png`, `roofline_memory_bandwidth.png`, `roofline_chart.png` |
| 6 | `results/codecarbon_emissions.csv` | `results/energy_carbon_results.json` | `plots/energy_training_vs_inference.png` |
| 7 | `results/pytorch_onnx_raw_latency.csv`, `pytorch_onnx_results.csv` | `results/pytorch_onnx_summary.json` | `plots/pytorch_vs_onnx.png` |
| repeat vs initial | `results/initial_run/`, `results/monitor/` | — | `plots/initial_vs_repeat.png` |
| all | — | `results/verification_report.json` | — |

## Reproducibility notes

- Seed 42 fixes the selection of benchmark images, the training run and the random matrices.
- Accuracy and FLOP counts are deterministic. Timings depend on machine state (temperature, background load), so expect a few percent difference between runs. The scripts store the pre-flight conditions (AC power, background CPU load) with every result.
- CodeCarbon runs offline (`OfflineEmissionsTracker`, country `POL` because the experiments were run in Warsaw; India is reported only as a secondary comparison), so no data is sent to any web service.
- During every experiment the scripts record the effective CPU clock (Windows `typeperf`) and the CPU time used by other processes, because both strongly affect the timings (see the report).
