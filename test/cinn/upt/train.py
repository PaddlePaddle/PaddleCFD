#!/usr/bin/env python3
"""Real-data UPT dynamic/full-graph CINN training in separate GPU processes."""
import argparse
import csv
import json
import math
import re
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml
from common import REPO_ROOT
from common import UPT_DIR
from common import make_env
from common import source_manifest


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["both", "dynamic", "cinn"], default="both")
    parser.add_argument("--hp", type=Path, default=Path(__file__).with_name("train.yaml"))
    parser.add_argument("--device", default="0", help="One physical GPU ID")
    parser.add_argument("--updates", type=int, default=500)
    parser.add_argument("--warmup-updates", type=int, default=50)
    parser.add_argument("--loss-start", type=int, default=400)
    parser.add_argument("--loss-end", type=int, default=500)
    parser.add_argument("--output-dir", type=Path, help="New directory for this run")
    args = parser.parse_args()
    if args.updates <= 0 or not 0 <= args.warmup_updates < args.updates:
        parser.error("Require updates > warmup-updates >= 0")
    if not 1 <= args.loss_start <= args.loss_end <= args.updates:
        parser.error("Require 1 <= loss-start <= loss-end <= updates")
    return args


def collect(run_dir, stage, args, wall_time, compiler_marker):
    def load(name):
        return yaml.safe_load((stage / "primitive" / name).read_text(encoding="utf-8"))

    entries, config, summary = load("entries.yaml"), load("config.yaml"), load("summary.yaml")
    losses = {int(k): float(v) for k, v in entries["loss/online/total/U1"].items()}
    times = {int(k): float(v) for k, v in entries["profiling/train_update_time/0/update"].items()}
    data_times = {int(k): float(v) for k, v in entries["profiling/train_data_time/0/update"].items()}
    expected = set(range(1, args.updates + 1))
    if any(set(values) != expected for values in (losses, times, data_times)):
        raise RuntimeError("Missing or unexpected update records; see raw training log")
    if not all(math.isfinite(v) for v in losses.values()):
        raise RuntimeError("Non-finite training loss")
    if not all(math.isfinite(v) and v > 0 for v in times.values()):
        raise RuntimeError("Invalid update timing")
    batch = config["trainer"]["effective_batch_size"]
    with (run_dir / "per_update.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["update", "loss", "update_seconds", "data_seconds", "samples_per_second"])
        for key in sorted(expected):
            writer.writerow([key, losses[key], times[key], data_times[key], batch / times[key]])
    windows = {}
    for name, first, last in (
        ("steady", args.warmup_updates + 1, args.updates),
        ("late_loss", args.loss_start, args.loss_end),
    ):
        keys = range(first, last + 1)
        windows[name] = {
            "first_update": first,
            "last_update": last,
            "count": len(keys),
            "mean_loss": statistics.mean(losses[k] for k in keys),
            "std_loss": statistics.pstdev(losses[k] for k in keys),
            "mean_update_seconds": statistics.mean(times[k] for k in keys),
            "samples_per_second": batch * len(keys) / sum(times[k] for k in keys),
            "samples_per_second_including_data": batch * len(keys) / sum(times[k] + data_times[k] for k in keys),
        }
    shutil.copy2(stage / "log.txt", run_dir / "log.txt")
    shutil.copy2(stage / "hp_resolved.yaml", run_dir / "hp_resolved.yaml")
    shutil.copytree(stage / "primitive", run_dir / "primitive")
    return {
        "stage_dir": str(stage),
        "wall_time_seconds": wall_time,
        "compiler_marker_found": compiler_marker,
        "updates": len(losses),
        "precision": config["trainer"]["precision"],
        "effective_batch_size": batch,
        "micro_batch_size": config["trainer"].get("max_batch_size"),
        "seed": config.get("seed"),
        "first_update_seconds": times[1],
        "final_loss": losses[args.updates],
        "best_test_loss": summary.get("loss/test/total/min"),
        "windows": windows,
        "initialization_sha256": json.loads((run_dir / "initialization_signature.json").read_text())["sha256"],
    }


def run_mode(mode, hp, output, args):
    run_dir = output / mode
    run_dir.mkdir()
    compiler = "none" if mode == "dynamic" else "cinn"
    command = [
        sys.executable,
        "-u",
        str(Path(__file__).with_name("train_entry.py")),
        "--accelerator",
        "gpu",
        "--devices",
        str(args.device),
        "--wandb_mode",
        "disabled",
        "--cuda_profiling",
        "--compiler",
        compiler,
        "--name",
        f"upt_cinn_test_{mode}",
        "--hp",
        str(hp),
    ]
    env = make_env(compiler, args.device)
    env["UPT_RUN_OUTPUT"] = str(run_dir)
    save(run_dir / "launch.json", {"command": command, "device": args.device, "source_sha256": source_manifest()})
    started = time.perf_counter()
    stage = None
    marker = False
    with (run_dir / "console.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=UPT_DIR,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
        )
        try:
            for line in process.stdout:
                log.write(line)
                print(f"[{mode}] {line}", end="", flush=True)
                marker |= "build_cinn_pass" in line or "FusionOp count" in line
                match = re.search(r"log file:\s*(.+)$", line)
                if match:
                    path = Path(match.group(1).strip())
                    stage = (path if path.is_absolute() else UPT_DIR / path).resolve().parent
            code = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
    if code != 0:
        raise RuntimeError(f"{mode} exited {code}; see {run_dir / 'console.log'}")
    if stage is None:
        raise RuntimeError("Could not locate training stage log")
    if mode == "cinn" and not marker:
        raise RuntimeError("No CINN compilation marker found; inspect console.log")
    result = collect(run_dir, stage, args, time.perf_counter() - started, marker)
    save(run_dir / "result.json", result)
    return result


def main():
    args = parse_args()
    output = (
        args.output_dir or REPO_ROOT / "output/UPT/cinn" / datetime.now().strftime("%Y%m%d_%H%M%S") / "train"
    ).resolve()
    hp = yaml.safe_load(args.hp.resolve().read_text(encoding="utf-8"))
    hp["trainer"].update(stop_at_update=args.updates, log_every_n_epochs=None, log_every_n_updates=1)
    output.mkdir(parents=True, exist_ok=False)
    hp_path = output / "train.yaml"
    hp_path.write_text(yaml.safe_dump(hp, sort_keys=False), encoding="utf-8")
    # StaticConfig requires this directory to exist, independent of benchmark outputs.
    (REPO_ROOT / "output/UPT").mkdir(parents=True, exist_ok=True)
    sources = source_manifest()
    save(output / "source_manifest.json", sources)
    modes = ("dynamic", "cinn") if args.mode == "both" else (args.mode,)
    results = {mode: run_mode(mode, hp_path, output, args) for mode in modes}
    if source_manifest() != sources:
        raise RuntimeError("Model sources changed during the benchmark")
    comparison = {}
    if args.mode == "both":
        dynamic, cinn = results["dynamic"], results["cinn"]
        if dynamic["initialization_sha256"] != cinn["initialization_sha256"]:
            raise RuntimeError("Initial model weights differ")
        d, c = dynamic["windows"], cinn["windows"]
        comparison = {
            "training_throughput_gain_percent": (
                c["steady"]["samples_per_second"] / d["steady"]["samples_per_second"] - 1
            )
            * 100,
            "late_loss_absolute_difference": c["late_loss"]["mean_loss"] - d["late_loss"]["mean_loss"],
            "late_loss_relative_difference_percent": (c["late_loss"]["mean_loss"] / d["late_loss"]["mean_loss"] - 1)
            * 100,
        }
    save(
        output / "result.json",
        {
            "runs": results,
            "comparison": comparison,
            "source_sha256": sources,
            "method": {
                "step": "one optimizer update including gradient accumulation",
                "compile_scope": "core model, full_graph=True; preparation and loss remain outside",
                "timing": "CUDA-synchronized trainer update time; excludes data/eval/logs and warmup",
                "precision_note": "BF16 trainer; attention internally uses BF16 even without autocast",
                "python": sys.version,
            },
        },
    )
    print(json.dumps({"output": str(output), "comparison": comparison}, indent=2))


if __name__ == "__main__":
    main()
