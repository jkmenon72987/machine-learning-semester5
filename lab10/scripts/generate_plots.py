"""
Lab 10 - figures from the saved results (no new measurements).

    plots/load_test_latency.png      p50/p95/p99 vs concurrency (default server and 1-thread server)
    plots/load_test_throughput.png   requests/s vs concurrency
    plots/latency_breakdown.png      offline model latency vs online request latency (1 user)
    plots/drift_monitoring.png       daily KS p-value and PSI with alert thresholds
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
RESULTS, PLOTS = LAB_DIR / "results", LAB_DIR / "plots"
PLOTS.mkdir(exist_ok=True)
BLUE, ORANGE, GREY, INK = "#2a78d6", "#eb6834", "#8a8a85", "#2b2b2a"
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b5b4ad",
    "axes.grid": True, "grid.color": "#e6e5e0", "axes.axisbelow": True, "legend.frameon": False,
    "font.size": 9, "axes.titlesize": 11, "axes.labelsize": 10, "lines.linewidth": 2, "lines.markersize": 7,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
})


def load(name):
    path = RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def save(fig, name):
    fig.tight_layout()
    fig.savefig(PLOTS / name, dpi=150)
    plt.close(fig)
    print(f"Saved: lab10/plots/{name}")


def load_test_plots():
    default, single = load("load_test_summary.json"), None
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for summary, color, label in ((default, BLUE, "server"),
                                  (single, ORANGE, "1 PyTorch thread per request")):
        if not summary:
            continue
        users = [r["users"] for r in summary["levels"]]
        for key, style in (("p50_ms", "-"), ("p95_ms", "--"), ("p99_ms", ":")):
            ax.plot(users, [r[key] for r in summary["levels"]], style, marker="o", color=color,
                    label=key[:3])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([1, 10, 50, 100], ["1", "10", "50", "100"])
    ax.set_xlabel("Concurrent users (log scale)")
    ax.set_ylabel("Client-observed latency (ms, log scale)")
    ax.set_title("Task 4: POST /predict latency under load (Locust, 60 s per level)")
    ax.legend(fontsize=7.5, loc="upper left")
    save(fig, "load_test_latency.png")

    fig, ax = plt.subplots(figsize=(8, 4.6))
    for summary, color, marker, label in ((default, BLUE, "o", "4 threads per request (default)"),
                                          (single, ORANGE, "s", "1 thread per request")):
        if not summary:
            continue
        users = [r["users"] for r in summary["levels"]]
        ax.plot(users, [r["throughput_rps"] for r in summary["levels"]], marker=marker, color=color, label=label)
    ax.set_xscale("log")
    ax.set_xticks([1, 10, 50, 100], ["1", "10", "50", "100"])
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Concurrent users (log scale)")
    ax.set_ylabel("Throughput (successful requests per second)")
    ax.set_title("Task 4: throughput vs concurrency")
    save(fig, "load_test_throughput.png")


def breakdown_plot():
    offline, default = load("offline_benchmark.json"), load("load_test_summary.json")
    if not (offline and default):
        return
    one_user = default["levels"][0]
    stages = offline["stages"]
    rows = [("Lab 9: model forward (offline)", offline["lab9_offline_model_latency"].get("p50_ms")),
            ("Lab 10: model forward (offline)", stages["A_model_forward"]["p50_ms"]),
            ("validate + tensor + forward + softmax", stages["B_validate_tensor_forward_softmax"]["p50_ms"]),
            ("JSON parse + Pydantic validation", stages["C_json_parse_and_pydantic_validation"]["p50_ms"]),
            ("server handler (logged), 1 user", one_user["server_handler_ms"]["p50_ms"]),
            ("client-observed request, 1 user", one_user["p50_ms"])]
    rows = [r for r in rows if r[1] is not None]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    colors = [GREY, BLUE, BLUE, BLUE, ORANGE, ORANGE]
    ax.barh([r[0] for r in rows][::-1], [r[1] for r in rows][::-1], color=colors[:len(rows)][::-1], height=0.6)
    for y, (_, value) in enumerate(rows[::-1]):
        ax.text(value, y, f"  {value:.2f} ms", va="center", fontsize=8)
    ax.set_xlabel("p50 latency (ms)")
    fig.set_size_inches(9, 4.4)
    ax.set_title("Offline model latency vs online request latency (p50, one request at a time)")
    ax.set_xlim(0, max(r[1] for r in rows) * 1.25)
    save(fig, "latency_breakdown.png")


def drift_plot():
    drift = load("drift_simulation.json")
    if not drift:
        return
    days = drift["daily"]
    labels = [f"day {d['day']}\n+{d['shift_grey_levels']}" for d in days]
    x = np.arange(len(days))
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.4))
    for key, color, marker, name in (("ks_p_mean", BLUE, "o", "input mean"), ("ks_p_std", ORANGE, "s", "input std")):
        left.semilogy(x, [max(d[key], 1e-300) for d in days], marker=marker, color=color, label=f"KS p-value, {name}")
    left.axhline(0.01, color=INK, linestyle="--", linewidth=1.2, label="alert threshold p = 0.01")
    left.set_xticks(x, labels)
    left.set_ylabel("KS test p-value (log scale)")
    left.set_title("KS test per day (window = 500 requests)")
    left.legend(fontsize=8, loc="lower left")
    for key, color, marker, name in (("psi_mean", BLUE, "o", "input mean"), ("psi_std", ORANGE, "s", "input std")):
        right.plot(x, [d[key] for d in days], marker=marker, color=color, label=f"PSI, {name}")
    right.axhline(0.2, color=INK, linestyle="--", linewidth=1.2, label="alert threshold PSI = 0.2")
    right.set_xticks(x, labels)
    right.set_ylabel("Population Stability Index")
    right.set_title("PSI per day")
    right.legend(fontsize=8, loc="upper left")
    for axis in (left, right):
        for i, d in enumerate(days):
            if d["drift_alert"]:
                axis.axvspan(i - 0.4, i + 0.4, color="#f6d5c8", alpha=0.5, zorder=0)
    fig.suptitle("Task 6: drift monitoring - days 3-5 receive images 40 grey levels brighter (shaded = ALERT)",
                 fontsize=11)
    save(fig, "drift_monitoring.png")


if __name__ == "__main__":
    sys.path.insert(0, str(LAB_DIR))
    load_test_plots()
    breakdown_plot()
    drift_plot()
