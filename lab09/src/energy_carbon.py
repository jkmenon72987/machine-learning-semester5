"""
Lab 9 - Task 6: Energy and carbon estimation with CodeCarbon.

Workloads (CPU only, 4 PyTorch threads):
  1. Training run: OversizedCNN trained from scratch with the Lab 7 recipe
     (Fashion-MNIST 55,000-image training split, 5 epochs, batch 128, Adam 1e-3,
     seed 42). The trained weights are only evaluated, not saved: the Lab 7
     checkpoint stays the reference model.
  2. Inference run: the existing trained checkpoint classifies the full
     10,000-image test set once (batch 128, images preloaded before tracking).

CodeCarbon 2.4.2 cannot read CPU power counters for this AMD CPU on Windows,
and the Ryzen 5 7520U is not in its CPU database, so it uses "constant mode":
CPU power = 50 % of an assumed TDP, all the time. Two trackers run side by side:
  * primary   - default_cpu_power = 15 W (AMD's published TDP) -> 7.5 W
  * reference - CodeCarbon's untuned fallback (85 W generic TDP) -> 42.5 W
RAM power is CodeCarbon's own estimate (3 W per 8 GB). OfflineEmissionsTracker
is used, so no data is sent to any web service.

Outputs:
    results/energy_carbon_results.json
    results/codecarbon_emissions.csv   (raw CodeCarbon log, primary tracker)
"""

import json
import logging
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from common import (CONFIG, RESULTS_DIR, RunMonitor, fashion_mnist, hardware_environment, load_model,
                    preflight, save_json, set_protocol_threads, set_seed)

try:
    import codecarbon
    from codecarbon import OfflineEmissionsTracker
except ImportError as error:  # pragma: no cover - dependency message
    raise SystemExit("CodeCarbon is required: pip install codecarbon==2.4.2") from error

logging.getLogger("codecarbon").setLevel(logging.WARNING)
ENERGY = CONFIG["energy"]


def make_trackers(name):
    common = dict(country_iso_code=ENERGY["country_iso_code"],
                  measure_power_secs=ENERGY["measure_power_secs"],
                  tracking_mode="machine", log_level="warning")
    primary = OfflineEmissionsTracker(project_name=f"lab09_{name}_tdp15w",
                                      default_cpu_power=ENERGY["cpu_power_tdp_w"],
                                      output_dir=str(RESULTS_DIR), output_file="codecarbon_emissions.csv",
                                      save_to_file=True, **common)
    reference = OfflineEmissionsTracker(project_name=f"lab09_{name}_codecarbon_default",
                                        save_to_file=False, **common)
    return primary, reference


def summarise(tracker):
    """Values reported by CodeCarbon. Only the duration is measured; power is
    assumed (constant mode) and energy/emissions are estimates derived from it."""
    data = tracker.final_emissions_data
    return {
        "duration_s": data.duration,                 # MEASURED (wall clock)
        "cpu_power_w_assumed": data.cpu_power,       # ASSUMED: 50 % of the TDP setting
        "ram_power_w_assumed": data.ram_power,       # ASSUMED: CodeCarbon rule of thumb
        "energy_kwh": data.energy_consumed,          # ESTIMATE = assumed power x measured time
        "cpu_energy_kwh": data.cpu_energy,
        "ram_energy_kwh": data.ram_energy,
        "emissions_kg_co2eq": data.emissions,        # ESTIMATE = energy x grid carbon intensity
        "carbon_intensity_g_per_kwh_used": 1000 * data.emissions / data.energy_consumed,
        "country": data.country_name,
        "tracking_mode": data.tracking_mode,
        "cpu_model": data.cpu_model,
    }


def tracked(name, workload):
    """Run `workload()` under both trackers; return its result and both summaries."""
    primary, reference = make_trackers(name)
    with RunMonitor(f"task6_{name}") as monitor:
        primary.start()
        reference.start()
        result = workload()
        reference.stop()
        primary.stop()
    return result, {"primary_tdp_15w": summarise(primary),
                    "reference_codecarbon_default": summarise(reference),
                    "monitor": monitor.summary()}


def training_workload():
    settings = ENERGY["training"]
    set_seed()
    train_subset, _ = random_split(fashion_mnist(train=True), settings["train_val_split"],
                                   generator=torch.Generator().manual_seed(CONFIG["seed"]))
    loader = DataLoader(train_subset, batch_size=settings["batch_size"], shuffle=True, num_workers=0)
    from models import OversizedCNN
    model = OversizedCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    criterion = nn.CrossEntropyLoss()
    history = []
    for epoch in range(settings["epochs"]):
        model.train()
        start, total_loss = time.perf_counter(), 0.0
        for images, labels in loader:
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
        history.append({"epoch": epoch + 1, "train_loss": total_loss / len(train_subset),
                        "seconds": time.perf_counter() - start})
        print(f"  epoch {epoch + 1}: loss {history[-1]['train_loss']:.4f} ({history[-1]['seconds']:.1f} s)")
    return model, history


def test_tensors():
    test = fashion_mnist(train=False)
    images = torch.stack([test[i][0] for i in range(len(test))])
    return images, test.targets.clone()


def accuracy(model, images, labels, batch_size):
    model.eval()
    correct = 0
    with torch.inference_mode():
        for i in range(0, len(images), batch_size):
            correct += int((model(images[i:i + batch_size]).argmax(1) == labels[i:i + batch_size]).sum())
    return correct / len(images)


def main():
    set_seed()
    set_protocol_threads()
    csv_path = RESULTS_DIR / "codecarbon_emissions.csv"
    if csv_path.exists():
        csv_path.unlink()  # keep only this run's raw log

    images, labels = test_tensors()
    batch = ENERGY["inference"]["batch_size"]

    # --- 1. Inference run (existing trained model) -----------------------
    conditions_inference = preflight("task6_inference")
    model = load_model()
    print("Inference run: 10,000 test images ...")
    inference_accuracy, inference_energy = tracked("inference",
                                                   lambda: accuracy(model, images, labels, batch))

    # --- 2. Training run (Lab 7 recipe) ----------------------------------
    conditions_training = preflight("task6_training")
    print("Training run: OversizedCNN, 5 epochs ...")
    (trained, history), training_energy = tracked("training", training_workload)
    trained_accuracy = accuracy(trained, images, labels, batch)  # not tracked

    intensity = json.loads((Path(codecarbon.__file__).parent / "data" / "private_infra" /
                            "global_energy_mix.json").read_text())
    other = ENERGY["comparison_country_iso_code"]
    other_intensity = intensity[other]["carbon_intensity"]

    def with_comparison(block):
        for key, tracker in block.items():
            if key == "monitor":
                continue
            tracker[f"emissions_kg_co2eq_if_{other}"] = tracker["energy_kwh"] * other_intensity / 1000
        return block

    train_kwh = training_energy["primary_tdp_15w"]["energy_kwh"]
    infer_kwh = inference_energy["primary_tdp_15w"]["energy_kwh"]
    results = {
        "task": "Task 6 - energy and carbon estimation (CodeCarbon)",
        "codecarbon_version": codecarbon.__version__,
        "tracker": "OfflineEmissionsTracker (no network), tracking_mode='machine'",
        "measure_power_secs": ENERGY["measure_power_secs"],
        "cpu_power_method": ("constant mode: CodeCarbon cannot read CPU power on this AMD CPU under Windows "
                             "and the CPU is not in its TDP database; CPU power = 50% of TDP"),
        "what_is_measured": {
            "measured": "wall-clock duration of each run",
            "assumed": "CPU power (constant 50% of the TDP setting, NOT measured), RAM power (CodeCarbon rule of thumb)",
            "estimated": "energy = assumed power x measured duration; CO2-eq = estimated energy x grid carbon intensity",
            "tdp_note": "TDP is AMD's thermal design power rating, not a measurement of actual power draw",
        },
        "primary_assumption": f"default_cpu_power = {ENERGY['cpu_power_tdp_w']} W (AMD published default TDP)",
        "reference_assumption": "CodeCarbon fallback: generic 85 W TDP",
        "country_iso_code": ENERGY["country_iso_code"],
        "region_note": ("Primary region Poland: the experiments were run in Warsaw. India is a secondary "
                        "comparison only (the laptop's Windows region setting), computed as the same estimated "
                        "energy x CodeCarbon's India carbon intensity."),
        "carbon_intensity_source": "CodeCarbon global_energy_mix.json (Our World in Data, 2022)",
        "carbon_intensity_g_per_kwh": {ENERGY["country_iso_code"]: intensity[ENERGY["country_iso_code"]]["carbon_intensity"],
                                       other: other_intensity},
        "hardware": {k: v for k, v in hardware_environment().items()
                     if k in ("cpu_model", "physical_cores", "logical_threads", "ram_total_gb", "os",
                              "torch", "cuda_available")},
        "threads": torch.get_num_threads(),
        "training": {
            "workload": "OversizedCNN trained from scratch (Lab 7 recipe)",
            "dataset": "Fashion-MNIST, 55,000-image training split (seed 42), ToTensor + Normalize",
            "epochs": ENERGY["training"]["epochs"], "batch_size": ENERGY["training"]["batch_size"],
            "optimizer": f"Adam, lr {ENERGY['training']['learning_rate']}",
            "parameters": sum(p.numel() for p in trained.parameters()),
            "history": history,
            "test_accuracy_after_training": trained_accuracy,
            "energy": with_comparison(training_energy),
            "preflight": conditions_training,
        },
        "inference": {
            "workload": "existing trained checkpoint classifies the 10,000-image test set once",
            "checkpoint": CONFIG["model"]["checkpoint"],
            "images": len(images), "batch_size": batch,
            "test_accuracy": inference_accuracy,
            "energy": with_comparison(inference_energy),
            "energy_per_image_j": infer_kwh * 3.6e6 / len(images),
            "preflight": conditions_inference,
        },
        "comparison": {
            "training_over_inference_energy": train_kwh / infer_kwh,
            "inference_runs_equal_to_one_training_run": train_kwh / infer_kwh,
            "images_classified_for_training_energy": train_kwh / infer_kwh * len(images),
        },
    }
    save_json(results, "energy_carbon_results.json")
    for name, block in (("Training", training_energy), ("Inference", inference_energy)):
        p, r = block["primary_tdp_15w"], block["reference_codecarbon_default"]
        print(f"{name}: {p['duration_s']:.1f} s | {p['energy_kwh'] * 1000:.3f} Wh "
              f"({p['emissions_kg_co2eq'] * 1000:.3f} g CO2eq) with 15 W TDP | "
              f"{r['energy_kwh'] * 1000:.3f} Wh with CodeCarbon default")
    print(f"Trained model test accuracy {trained_accuracy:.4f}; training/inference energy "
          f"{train_kwh / infer_kwh:.0f}x")


if __name__ == "__main__":
    main()
