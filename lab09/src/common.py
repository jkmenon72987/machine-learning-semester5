"""
Lab 9: Benchmarking and Acceleration Concepts - shared utilities.

Every experiment imports this module so that all measurements follow the same
protocol (lab09/benchmark_protocol.md):

* one configuration file (configs/config.yaml), seed 42
* the same trained model (Lab 7 OversizedCNN) and the same real test images
* the same timer (time.perf_counter_ns), warm-up and repetition counts
* the same percentile definitions
* a pre-flight check of the controlled conditions before each experiment
"""

import contextlib
import csv
import json
import os
import platform
import random
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning)  # pynvml notice inside torch.cuda
warnings.filterwarnings("ignore", message=".*TypedStorage is deprecated.*")

import torch  # noqa: E402

try:
    import yaml
    from torchvision import datasets, transforms
except ImportError as error:  # pragma: no cover - dependency message
    raise SystemExit(f"Missing dependency ({error}). Install from the root requirements.txt") from error

# --------------------------------------------------------------------------
# Paths (relative to the project root, never hard-coded)
# --------------------------------------------------------------------------

LAB_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = LAB_DIR.parent
RESULTS_DIR = LAB_DIR / "results"
PLOTS_DIR = LAB_DIR / "plots"
for _directory in (RESULTS_DIR, PLOTS_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

with open(LAB_DIR / "configs" / "config.yaml", "r", encoding="utf-8") as _file:
    CONFIG = yaml.safe_load(_file)

PROTOCOL = CONFIG["protocol"]

# Reuse the Lab 7 architecture instead of redefining it.
sys.path.insert(0, str(PROJECT_ROOT / "lab07" / "src"))
from models import OversizedCNN  # noqa: E402


# --------------------------------------------------------------------------
# Reproducibility and file helpers
# --------------------------------------------------------------------------

def set_seed(seed=None):
    seed = CONFIG["seed"] if seed is None else seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rel(path):
    return str(Path(path).resolve().relative_to(PROJECT_ROOT)).replace("\\", "/")


def save_json(data, name):
    path = RESULTS_DIR / name
    path.write_text(json.dumps(data, indent=4), encoding="utf-8")
    print(f"Saved: {rel(path)}")
    return path


def load_json(name):
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def save_csv(rows, name):
    path = RESULTS_DIR / name
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {rel(path)}")
    return path


# --------------------------------------------------------------------------
# Thread control
# --------------------------------------------------------------------------

@contextlib.contextmanager
def torch_threads(count):
    """Temporarily set PyTorch intra-op threads and always restore the original."""
    original = torch.get_num_threads()
    torch.set_num_threads(count)
    try:
        yield
    finally:
        torch.set_num_threads(original)


def set_protocol_threads():
    torch.set_num_threads(PROTOCOL["default_threads"])


# --------------------------------------------------------------------------
# Model and data
# --------------------------------------------------------------------------

def load_model():
    path = PROJECT_ROOT / CONFIG["model"]["checkpoint"]
    if not path.exists():
        raise FileNotFoundError(f"Trained checkpoint missing: {path}")
    model = OversizedCNN()
    model.load_state_dict(torch.load(path, map_location="cpu"), strict=True)
    return model.eval()


def get_transform():
    data = CONFIG["data"]
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((data["normalize_mean"],), (data["normalize_std"],)),
    ])


def fashion_mnist(train):
    root = PROJECT_ROOT / CONFIG["data"]["root"]
    try:
        return datasets.FashionMNIST(root=str(root), train=train, download=False,
                                     transform=get_transform())
    except RuntimeError as error:
        raise SystemExit(f"Fashion-MNIST not found under {root} (expected from earlier labs)") from error


def benchmark_images(count):
    """`count` real, normalized test images chosen with seed 42 (same for every experiment)."""
    test = fashion_mnist(train=False)
    generator = torch.Generator().manual_seed(CONFIG["seed"])
    indices = torch.randperm(len(test), generator=generator)[:count]
    return torch.stack([test[int(i)][0] for i in indices]), [int(i) for i in indices]


# --------------------------------------------------------------------------
# Timing and statistics
# --------------------------------------------------------------------------

def time_call_ms(function, argument):
    """Wall-clock time of one call in milliseconds (perf_counter_ns)."""
    start = time.perf_counter_ns()
    function(argument)
    return (time.perf_counter_ns() - start) / 1e6


def percentile_summary(values_ms):
    values = np.asarray(values_ms, dtype=float)
    return {
        "count": int(values.size),
        "mean_ms": float(values.mean()),
        "std_ms": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "min_ms": float(values.min()),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "max_ms": float(values.max()),
    }


def run_protocol(function, inputs, warmup=None, repetitions=None):
    """Warm-up + timed repetitions following the protocol.

    `inputs` is indexed per iteration (wrapping around), so every iteration
    processes the same pre-loaded tensors in the same order for every runtime.
    Returns (warmup_times_ms, measured_times_ms).
    """
    warmup = PROTOCOL["warmup_iterations"] if warmup is None else warmup
    repetitions = PROTOCOL["repetitions"] if repetitions is None else repetitions
    warm = [time_call_ms(function, inputs[i % len(inputs)]) for i in range(warmup)]
    measured = [time_call_ms(function, inputs[(warmup + i) % len(inputs)])
                for i in range(repetitions)]
    return warm, measured


# --------------------------------------------------------------------------
# Environment and controlled conditions
# --------------------------------------------------------------------------

def _powershell(command):
    try:
        result = subprocess.run(["powershell", "-NoProfile", "-Command", command],
                                capture_output=True, text=True, timeout=30)
        return result.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None


def hardware_environment():
    """Inspect the actual machine (no assumptions)."""
    import psutil
    import onnxruntime
    try:
        import codecarbon
        codecarbon_version = codecarbon.__version__
    except ImportError:
        codecarbon_version = None

    cpu_name = _powershell("(Get-CimInstance Win32_Processor).Name") or platform.processor()
    max_clock = _powershell("(Get-CimInstance Win32_Processor).MaxClockSpeed")
    model = _powershell("(Get-CimInstance Win32_ComputerSystem).Model")
    memory_speed = _powershell("(Get-CimInstance Win32_PhysicalMemory | Select-Object -First 1).ConfiguredClockSpeed")
    disk = psutil.disk_usage(str(PROJECT_ROOT))
    return {
        "computer_model": model,
        "cpu_model": cpu_name.strip() if cpu_name else None,
        "architecture": platform.machine(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_threads": psutil.cpu_count(logical=True),
        "reported_max_clock_mhz": int(max_clock) if max_clock and max_clock.isdigit() else None,
        "ram_total_gb": round(psutil.virtual_memory().total / 1024 ** 3, 2),
        "ram_configured_speed_mts": int(memory_speed) if memory_speed and memory_speed.isdigit() else None,
        "disk_free_gb": round(disk.free / 1024 ** 3, 1),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "torch_cpu_only": torch.version.cuda is None and not torch.cuda.is_available(),
        "torch_default_threads": torch.get_num_threads(),
        "torch_parallel_backend": "OpenMP" if "OpenMP" in torch.__config__.parallel_info() else "other",
        "torch_uses_mkl": torch.backends.mkl.is_available(),
        "torch_uses_mkldnn": torch.backends.mkldnn.is_available(),
        "numpy": np.__version__,
        "onnxruntime": onnxruntime.__version__,
        "onnxruntime_providers": onnxruntime.get_available_providers(),
        "codecarbon": codecarbon_version,
        "psutil": psutil.__version__,
    }


def preflight(label):
    """Record the controlled conditions immediately before an experiment.

    The protocol requires AC power and no unnecessary applications. We cannot
    close the user's programs automatically, so we *measure* the background
    load and the power source and store them with every result file.
    """
    import psutil
    battery = psutil.sensors_battery()
    power_plan = _powershell("powercfg /getactivescheme")
    for process in psutil.process_iter():
        with contextlib.suppress(psutil.Error):
            process.cpu_percent(None)
    background = psutil.cpu_percent(interval=2.0)
    top = []
    for process in psutil.process_iter(["name"]):
        with contextlib.suppress(psutil.Error):
            usage = process.cpu_percent(None)
            # pid 0 is Windows' "System Idle Process" (idle time, not load).
            if usage > 1.0 and process.pid not in (0, os.getpid()):
                top.append((usage, process.info["name"]))
    top.sort(reverse=True)
    logical = psutil.cpu_count(logical=True)
    conditions = {
        "experiment": label,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "on_ac_power": None if battery is None else bool(battery.power_plugged),
        "battery_percent": None if battery is None else battery.percent,
        "power_plan": power_plan.split("(")[-1].rstrip(")") if power_plan else None,
        "background_cpu_percent_2s": background,
        # psutil reports per-process CPU as % of ONE logical CPU (can exceed 100);
        # the second figure converts it to % of the whole 8-thread machine.
        "top_background_processes": [f"{name} ({usage:.0f}% of one logical CPU = {usage / logical:.1f}% of machine)"
                                     for usage, name in top[:5]],
        "available_ram_gb": round(psutil.virtual_memory().available / 1024 ** 3, 2),
    }
    ok = conditions["on_ac_power"] is not False and background <= PROTOCOL["max_background_cpu_percent"]
    conditions["conditions_ok"] = ok
    print(f"[preflight] AC power: {conditions['on_ac_power']}, background CPU: {background:.1f}% "
          f"-> {'OK' if ok else 'WARNING: conditions not met'}")
    return conditions


# --------------------------------------------------------------------------
# Monitoring DURING measurements (protocol amendment 1)
# --------------------------------------------------------------------------

BASE_CLOCK_MHZ = 2800  # AMD base clock; Windows "% Processor Performance" is relative to it


class RunMonitor:
    """Record effective CPU clock and background CPU use while an experiment runs.

    * Effective clock: Windows performance counter
      "\\Processor Information(_Total)\\% Processor Performance" sampled every
      second by `typeperf` (a separate lightweight process). Effective MHz =
      percent x 2800 / 100. Raw samples are saved to results/monitor/<label>.csv.
    * Background CPU: CPU time used by every other process between start and
      stop (psutil), excluding this process, its children and typeperf.
    `mark(name)` stores time stamps so clocks can be averaged per segment.
    """

    def __init__(self, label):
        self.label = label
        self.path = RESULTS_DIR / "monitor" / f"{label}.csv"
        self.path.parent.mkdir(exist_ok=True)
        self.marks = []

    @staticmethod
    def _cpu_times():
        import psutil
        times = {}
        for process in psutil.process_iter(["name"]):
            with contextlib.suppress(psutil.Error):
                cpu = process.cpu_times()
                times[process.pid] = (process.info["name"], cpu.user + cpu.system)
        return times

    def __enter__(self):
        if self.path.exists():
            self.path.unlink()
        counter = r"\Processor Information(_Total)\% Processor Performance"
        self.typeperf = subprocess.Popen(["typeperf", counter, "-si", "1", "-f", "CSV", "-o", str(self.path), "-y"],
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.start_wall = time.time()
        self.start_times = self._cpu_times()
        return self

    def mark(self, name):
        self.marks.append((name, time.time()))

    def __exit__(self, *exc):
        import psutil
        end_times = self._cpu_times()
        self.end_wall = time.time()
        self.typeperf.terminate()
        self.typeperf.wait(timeout=10)
        own = {os.getpid(), self.typeperf.pid}
        with contextlib.suppress(psutil.Error):
            own |= {child.pid for child in psutil.Process().children(recursive=True)}
        usage = {}
        for pid, (name, end) in end_times.items():
            if pid in own or pid == 0 or name in ("typeperf.exe", "python.exe"):
                continue  # our own tools/workers; benchmark workers are python.exe
            # processes started during the run count from zero
            delta = end - self.start_times.get(pid, (name, 0.0))[1]
            if delta > 0:
                usage[name] = usage.get(name, 0.0) + delta
        self.background_cpu_seconds = usage
        self._clean_raw_file()
        return False

    def _clean_raw_file(self):
        """Rewrite typeperf output with a neutral header (typeperf's header contains the host name)."""
        if not self.path.exists():
            return
        with open(self.path, newline="", encoding="utf-8", errors="ignore") as file:
            rows = list(csv.reader(file))[1:]
        with open(self.path, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["timestamp_local", "percent_processor_performance", "effective_clock_mhz"])
            for row in rows:
                try:
                    writer.writerow([row[0], row[1], round(float(row[1]) * BASE_CLOCK_MHZ / 100, 1)])
                except (ValueError, IndexError):
                    continue

    def clock_samples(self):
        """[(unix_time, effective_mhz)] parsed from the typeperf CSV."""
        import datetime
        samples = []
        if not self.path.exists():
            return samples
        with open(self.path, newline="", encoding="utf-8", errors="ignore") as file:
            for row in list(csv.reader(file))[1:]:
                try:
                    stamp = datetime.datetime.strptime(row[0], "%m/%d/%Y %H:%M:%S.%f").timestamp()
                    samples.append((stamp, float(row[2])))
                except (ValueError, IndexError):
                    continue
        return samples

    def mean_clock(self, start=None, end=None):
        values = [mhz for stamp, mhz in self.clock_samples()
                  if (start is None or stamp >= start) and (end is None or stamp <= end)]
        return float(np.mean(values)) if values else None

    def segment_clocks(self):
        """Mean effective clock between consecutive marks (segment named by its start mark)."""
        stamps = self.marks + [("end", self.end_wall)]
        return {name: self.mean_clock(start, stamps[i + 1][1]) for i, (name, start) in enumerate(self.marks)}

    def summary(self):
        import psutil
        duration = self.end_wall - self.start_wall
        capacity = duration * psutil.cpu_count(logical=True)
        top = sorted(self.background_cpu_seconds.items(), key=lambda item: -item[1])
        clocks = [mhz for _, mhz in self.clock_samples()]
        return {
            "duration_s": duration,
            "effective_clock_mhz_mean": float(np.mean(clocks)) if clocks else None,
            "effective_clock_mhz_min": float(np.min(clocks)) if clocks else None,
            "effective_clock_mhz_max": float(np.max(clocks)) if clocks else None,
            "clock_samples": len(clocks),
            "clock_source": "typeperf \\Processor Information(_Total)\\% Processor Performance x 2800 MHz",
            "background_cpu_seconds_total": sum(self.background_cpu_seconds.values()),
            "background_share_of_machine_percent": 100 * sum(self.background_cpu_seconds.values()) / capacity,
            "background_top_processes": [
                {"process": name, "cpu_seconds": round(seconds, 2),
                 "share_of_machine_percent": round(100 * seconds / capacity, 2)} for name, seconds in top[:8]],
            "raw_clock_file": rel(self.path),
        }
