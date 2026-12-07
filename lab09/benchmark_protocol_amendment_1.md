# Lab 9 — Benchmark Protocol, Amendment 1

**Date:** 2026-12-03 · Applies to the controlled repeat of Tasks 2–7.

The original protocol ([benchmark_protocol.md](benchmark_protocol.md)) is unchanged; its SHA-256 is still verified. This amendment was written **after** the initial run had been analysed, before the repeat was measured. It states what was changed and why, so that nothing is changed silently.

## Reasons

A technical review of the initial run found four problems:

1. **Background load was only checked before each experiment.** The pre-flight check measured background CPU load for 2 s *before* each experiment (5.5–12.1% of the machine), but not *during* the measurements. VS Code, Chrome, ChatGPT and the Claude desktop app were open.
2. **The CPU clock varied and was not recorded.** In Task 7, per-run p50 latencies were bimodal. For example, PyTorch at batch 32 ran at either about 10.3 ms or about 15.9 ms per batch, a ratio of 1.54. This is very close to the ratio of the boost and base clocks (4.3 / 2.8 = 1.54). The CPU clock was not recorded, so this could not be confirmed.
3. **The Task 7 test assumed normality.** The Welch t-test assumes normally distributed per-run medians, which bimodal data do not satisfy.
4. **Wrong carbon region.** The carbon-intensity region was India (the laptop's Windows region setting), but the experiments were carried out in Warsaw, Poland.

## Changes

1. **Run rules.** Before the repeat, the user was asked to close unnecessary applications, and chose to run the repeat with them open (VS Code, Chrome, ChatGPT). Their CPU use is not avoided; instead it is now **measured during every run** (change 2) and reported with the results. The Claude desktop app could not be closed in any case, because it runs the scripts. The laptop stays on AC power and the experiments run strictly one at a time, as before.
2. **Monitoring during measurement** (`RunMonitor` in `src/common.py`):
   - **Effective CPU clock:** sampled every second with Windows `typeperf` (`\Processor Information(_Total)\% Processor Performance` × 2800 MHz) and saved to `results/monitor/*.csv`. The mean clock is stored for every configuration or run.
   - **Background CPU time:** the CPU time of every other process between the start and end of the experiment, reported as a percentage of total machine capacity (8 logical CPUs). The benchmark's own Python processes and `typeperf` are excluded.
   - **Pre-flight units clarified:** per-process figures are now labelled as a percentage of *one* logical CPU *and* of the whole machine. For example, `claude.exe (16%)` meant 16% of one logical CPU, about 2% of the machine.
3. **Task 7 statistics.**
   - **Observations:** the 5 per-run p50 values of each runtime. The 100 samples inside a run are autocorrelated and are never used as independent observations.
   - **Primary test:** exact two-sided **Mann-Whitney U**, which makes no normality assumption. With 5 vs 5 runs the smallest possible p-value is 2/252 = 0.0079, reached only when every run of one runtime is faster than every run of the other.
   - **Secondary tests:** the Welch t-test (the original rule, kept for transparency) and a paired t-test on log p50 of back-to-back runs (each pair shares the same machine state).
   - **Effect size:** the geometric mean of the per-pair PyTorch / ONNX Runtime ratios.
4. **Energy region:** CodeCarbon country = **POL** (Poland). India is kept only as a secondary comparison.
5. **Peak-FLOP/s source:** the FMA-pipe count and width are now taken from Agner Fog's microarchitecture manual (ch. 22, Table 22.1), with the Wikipedia FLOPS table as a secondary source.

Everything else — model, inputs, seed 42, 10 warm-up, 100 repetitions, timer, thread settings, batch sizes, number of runs — is unchanged.

## Data handling

- **Initial results are archived, not deleted:** the initial-run files are kept unchanged in `results/initial_run/`.
- **The incomplete Task 7 attempt is kept too:** it measured all runs but crashed while writing its summary; its raw files are in `results/initial_run/task7_attempt1_incomplete/`.
- **Which results the report uses:** the repeat is reported as the primary result, and the report compares it with the initial run.
