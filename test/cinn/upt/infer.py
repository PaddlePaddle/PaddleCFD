#!/usr/bin/env python3
"""Benchmark matched UPT dynamic-graph and CINN inference in isolated processes."""

import argparse
import json
import platform
import shlex
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from common import REPO_ROOT as PADDLECFD_ROOT
from common import UPT_DIR
from common import make_env
from common import source_manifest


sys.path.insert(0, str(UPT_DIR))


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark UPT inference with dynamic graph and CINN.")
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--mode", choices=["both", "dynamic", "cinn"], default="both")
    parser.add_argument("--output-dir", type=Path, help="New directory for logs, predictions and JSON")
    parser.add_argument("--checkpoint", default="best_model.loss.test.total")
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--sample_idx", type=int, default=0)
    parser.add_argument("--device", default="0", help="physical GPU id")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=1, help="process repeats per mode")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--full_split",
        action="store_true",
        help="also warm and measure a range of samples from the selected split",
    )
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--num_samples", type=int)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--require_cinn_marker", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--compiled_mode",
        choices=["cinn", "cinn_full"],
        default="cinn_full",
        help="compiler mode compared against the dynamic baseline",
    )
    # Internal arguments used by the isolated worker processes.
    parser.add_argument(
        "--worker_mode",
        choices=["none", "cinn", "cinn_full"],
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--worker_output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--prediction_output", type=Path, help=argparse.SUPPRESS)
    return parser.parse_args()


def percentile(values, q):
    if not values:
        raise ValueError("cannot compute percentile of an empty sequence")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def latency_summary(values_ms):
    return {
        "count": len(values_ms),
        "mean_ms": statistics.mean(values_ms),
        "median_ms": statistics.median(values_ms),
        "p90_ms": percentile(values_ms, 90),
        "p95_ms": percentile(values_ms, 95),
        "min_ms": min(values_ms),
        "max_ms": max(values_ms),
        "stdev_ms": statistics.stdev(values_ms) if len(values_ms) > 1 else 0.0,
    }


def timed_forward(paddle, upt_eval, model, model_inputs):
    paddle.device.cuda.synchronize()
    started_at = time.perf_counter()
    prediction = upt_eval.forward_model(model=model, model_inputs=model_inputs)
    paddle.device.cuda.synchronize()
    return prediction, (time.perf_counter() - started_at) * 1000


def prepare_runtime(args):
    import eval as upt_eval

    upt_eval.import_runtime_deps()
    root = upt_eval.setup_imports()
    import paddle_utils  # noqa: F401
    from utils.data_container import DataContainer
    from utils.seed import set_seed

    paddle = upt_eval.paddle
    device = "gpu:0"
    paddle.set_device(device)
    set_seed(args.seed)
    run_dir = args.run_dir.resolve()
    hp = upt_eval.load_hp(run_dir)
    dataset = upt_eval.build_dataset(root=root, hp=hp, split=args.split)
    data_container = DataContainer(**{args.split: dataset})
    model = upt_eval.build_model(hp=hp, data_container=data_container, device=device)
    upt_eval.load_checkpoint(model=model, run_dir=run_dir, checkpoint=args.checkpoint)
    wrapped_dataset, collator = upt_eval.make_data(
        model=model,
        data_container=data_container,
        split=args.split,
    )
    if args.worker_mode in ("cinn", "cinn_full"):
        model = paddle.jit.to_static(model, backend="CINN", full_graph=args.worker_mode == "cinn_full")
    print(
        f"inference compiler mode: {args.worker_mode} "
        f"(backend={'CINN' if args.worker_mode != 'none' else 'None'})",
        flush=True,
    )
    return (
        upt_eval,
        paddle,
        device,
        dataset,
        data_container,
        model,
        wrapped_dataset,
        collator,
    )


def resolve_indices(args, dataset_len):
    if not 0 <= args.start_idx < dataset_len:
        raise IndexError(f"start_idx must be in [0, {dataset_len - 1}]")
    end_idx = dataset_len
    if args.num_samples is not None:
        if args.num_samples <= 0:
            raise ValueError("num_samples must be positive")
        end_idx = min(end_idx, args.start_idx + args.num_samples)
    return range(args.start_idx, end_idx)


def run_worker(args):
    (
        upt_eval,
        paddle,
        device,
        dataset,
        data_container,
        model,
        wrapped_dataset,
        collator,
    ) = prepare_runtime(args)

    if not 0 <= args.sample_idx < len(dataset):
        raise IndexError(f"sample_idx must be in [0, {len(dataset) - 1}]")
    model_inputs, _, _ = upt_eval.prepare_sample_inputs(
        wrapped_dataset=wrapped_dataset,
        collator=collator,
        sample_idx=args.sample_idx,
        device=device,
    )

    prediction, first_run_ms = timed_forward(
        paddle=paddle,
        upt_eval=upt_eval,
        model=model,
        model_inputs=model_inputs,
    )
    first_prediction = prediction.cpu().numpy()
    for _ in range(args.warmup):
        upt_eval.forward_model(model=model, model_inputs=model_inputs)
    paddle.device.cuda.synchronize()

    fixed_times = []
    for _ in range(args.repeat):
        prediction, elapsed_ms = timed_forward(
            paddle=paddle,
            upt_eval=upt_eval,
            model=model,
            model_inputs=model_inputs,
        )
        fixed_times.append(elapsed_ms)

    fixed = latency_summary(fixed_times)
    fixed.update(
        {
            "sample_idx": args.sample_idx,
            "num_points": int(first_prediction.size),
            "first_run_ms": first_run_ms,
            "samples_per_second": 1000 / fixed["mean_ms"],
            "points_per_second": int(first_prediction.size) * 1000 / fixed["mean_ms"],
        }
    )

    full_split = None
    if args.full_split:
        indices = list(resolve_indices(args, len(dataset)))
        # Warm every shape once. This keeps CINN compilation out of steady-state timing.
        for sample_idx in indices:
            sample_inputs, _, _ = upt_eval.prepare_sample_inputs(wrapped_dataset, collator, sample_idx, device)
            upt_eval.forward_model(model=model, model_inputs=sample_inputs)
        paddle.device.cuda.synchronize()

        split_times = []
        total_points = 0
        for sample_idx in indices:
            sample_inputs, target, _ = upt_eval.prepare_sample_inputs(wrapped_dataset, collator, sample_idx, device)
            _, elapsed_ms = timed_forward(
                paddle=paddle,
                upt_eval=upt_eval,
                model=model,
                model_inputs=sample_inputs,
            )
            split_times.append(elapsed_ms)
            total_points += int(target.numel())
        full_split = latency_summary(split_times)
        total_seconds = sum(split_times) / 1000
        full_split.update(
            {
                "start_idx": args.start_idx,
                "num_samples": len(indices),
                "num_points": total_points,
                "total_forward_seconds": total_seconds,
                "samples_per_second": len(indices) / total_seconds,
                "points_per_second": total_points / total_seconds,
            }
        )

    args.worker_output.parent.mkdir(parents=True, exist_ok=True)
    args.prediction_output.parent.mkdir(parents=True, exist_ok=True)
    upt_eval.np.save(args.prediction_output, first_prediction)
    result = {
        "mode": "dynamic" if args.worker_mode == "none" else "cinn",
        "compiler": args.worker_mode,
        "paddle_version": paddle.__version__,
        "device": paddle.get_device(),
        "fixed_sample": fixed,
        "full_split": full_split,
        "prediction_path": str(args.prediction_output.resolve()),
    }
    with args.worker_output.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    data_container.dispose()


def run_mode(mode, args, result_dir, trial):
    worker_output = result_dir / f"{mode}_r{trial:02d}.json"
    prediction_output = result_dir / f"{mode}_r{trial:02d}_prediction.npy"
    command = [
        args.python,
        str(Path(__file__).resolve()),
        "--run_dir",
        str(args.run_dir.resolve()),
        "--checkpoint",
        args.checkpoint,
        "--split",
        args.split,
        "--sample_idx",
        str(args.sample_idx),
        "--device",
        str(args.device),
        "--warmup",
        str(args.warmup),
        "--repeat",
        str(args.repeat),
        "--seed",
        str(args.seed),
        "--start_idx",
        str(args.start_idx),
        "--worker_mode",
        mode,
        "--worker_output",
        str(worker_output),
        "--prediction_output",
        str(prediction_output),
    ]
    if args.num_samples is not None:
        command.extend(["--num_samples", str(args.num_samples)])
    if args.full_split:
        command.append("--full_split")

    console_path = result_dir / f"{mode}_r{trial:02d}.console.log"
    print(f"\n[{mode} run {trial}] {shlex.join(command)}", flush=True)
    with console_path.open("w", encoding="utf-8") as console_file:
        process = subprocess.Popen(
            command,
            cwd=UPT_DIR,
            env=make_env(mode, args.device),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
        )
        compiler_marker = False
        for line in process.stdout:
            print(f"[{mode}] {line}", end="", flush=True)
            console_file.write(line)
            if "build_cinn_pass" in line or "FusionOp count" in line:
                compiler_marker = True
        return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"{mode} inference failed with exit code {return_code}; see {console_path}")
    with worker_output.open(encoding="utf-8") as file:
        result = json.load(file)
    result.update(
        {
            "trial": trial,
            "command": command,
            "console_path": str(console_path.resolve()),
            "compiler_marker_found": compiler_marker,
        }
    )
    return result


def summarize_runs(runs, section, field):
    values = [run[section][field] for run in runs]
    return {
        "count": len(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def compare_predictions(dynamic, cinn, rtol, atol):
    import numpy as np

    lhs = np.load(dynamic["prediction_path"])
    rhs = np.load(cinn["prediction_path"])
    if lhs.shape != rhs.shape:
        return {"allclose": False, "dynamic_shape": lhs.shape, "cinn_shape": rhs.shape}
    difference = np.abs(lhs.astype("float64") - rhs.astype("float64"))
    denominator = max(float(np.linalg.norm(lhs.astype("float64"))), 1e-12)
    return {
        "allclose": bool(np.allclose(lhs, rhs, rtol=rtol, atol=atol)),
        "rtol": rtol,
        "atol": atol,
        "max_abs_diff": float(difference.max()),
        "mean_abs_diff": float(difference.mean()),
        "relative_l2_diff": float(np.linalg.norm(difference) / denominator),
    }


def main():
    args = parse_args()
    if args.worker_mode:
        if args.worker_output is None or args.prediction_output is None:
            raise ValueError("worker output paths are required in worker mode")
        run_worker(args)
        return
    if args.warmup < 0 or args.repeat <= 0 or args.repeats <= 0:
        raise ValueError("warmup must be non-negative and repeat/repeats must be positive")
    if not args.run_dir.exists():
        raise FileNotFoundError(f"run directory does not exist: {args.run_dir}")

    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_dir = (args.output_dir or PADDLECFD_ROOT / "output/UPT/cinn" / run_stamp / "infer").resolve()
    result_dir.mkdir(parents=True, exist_ok=False)
    compiled_mode = args.compiled_mode
    runs = {"dynamic": [], "cinn": []}
    for trial in range(1, args.repeats + 1):
        order = ("none", compiled_mode) if trial % 2 else (compiled_mode, "none")
        for mode in order:
            if args.mode == "dynamic" and mode != "none":
                continue
            if args.mode == "cinn" and mode == "none":
                continue
            key = "dynamic" if mode == "none" else "cinn"
            runs[key].append(run_mode(mode, args, result_dir, trial))

    aggregate = {}
    for mode in ("dynamic", "cinn"):
        if not runs[mode]:
            continue
        aggregate[mode] = {
            "fixed_first_run_ms": summarize_runs(runs[mode], "fixed_sample", "first_run_ms"),
            "fixed_mean_latency_ms": summarize_runs(runs[mode], "fixed_sample", "mean_ms"),
            "fixed_median_latency_ms": summarize_runs(runs[mode], "fixed_sample", "median_ms"),
            "fixed_p90_latency_ms": summarize_runs(runs[mode], "fixed_sample", "p90_ms"),
            "fixed_samples_per_second": summarize_runs(runs[mode], "fixed_sample", "samples_per_second"),
        }
        if args.full_split:
            aggregate[mode]["full_samples_per_second"] = summarize_runs(runs[mode], "full_split", "samples_per_second")

    comparison = {}
    if args.mode == "both":
        dynamic_latency = aggregate["dynamic"]["fixed_mean_latency_ms"]["median"]
        cinn_latency = aggregate["cinn"]["fixed_mean_latency_ms"]["median"]
        comparison = {
            "fixed_latency_reduction_percent": (1 - cinn_latency / dynamic_latency) * 100,
            "fixed_speedup_ratio": dynamic_latency / cinn_latency,
            "fixed_speed_gain_percent": (dynamic_latency / cinn_latency - 1) * 100,
        }
        if args.full_split:
            dynamic_fps = aggregate["dynamic"]["full_samples_per_second"]["median"]
            cinn_fps = aggregate["cinn"]["full_samples_per_second"]["median"]
            comparison["full_throughput_gain_percent"] = (cinn_fps / dynamic_fps - 1) * 100

    correctness = [
        compare_predictions(dynamic, cinn, args.rtol, args.atol)
        for dynamic, cinn in zip(runs["dynamic"], runs["cinn"])
    ]
    all_cinn_marked = all(run["compiler_marker_found"] for run in runs["cinn"]) if runs["cinn"] else None
    report = {
        "schema_version": 1,
        "benchmark_type": "inference",
        "metadata": {
            "created_at": datetime.now().astimezone().isoformat(),
            "hostname": platform.node(),
            "platform": platform.platform(),
            "python": sys.version,
            "device": str(args.device),
            "run_dir": str(args.run_dir.resolve()),
            "checkpoint": args.checkpoint,
            "warmup": args.warmup,
            "repeat": args.repeat,
            "repeats": args.repeats,
            "seed": args.seed,
            "compiled_mode": compiled_mode,
            "source_sha256": source_manifest(),
            "precision": "FP32 parameters/inputs; attention internally casts q/k/v to BF16",
        },
        "runs": runs,
        "aggregate": aggregate,
        "comparison": comparison,
        "validation": {
            "all_cinn_compiler_markers_found": all_cinn_marked,
            "output_comparisons": correctness,
            "all_outputs_close": all(item["allclose"] for item in correctness) if correctness else None,
        },
    }
    output_path = args.output or result_dir / "result.json"
    if not output_path.is_absolute():
        output_path = Path.cwd() / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")

    print("\nUPT inference benchmark")
    print("mode       latency(ms)  samples/s")
    for mode in ("dynamic", compiled_mode):
        aggregate_key = "dynamic" if mode == "dynamic" else "cinn"
        if aggregate_key not in aggregate:
            continue
        print(
            f"{mode:<10} "
            f"{aggregate[aggregate_key]['fixed_mean_latency_ms']['median']:>11.3f} "
            f"{aggregate[aggregate_key]['fixed_samples_per_second']['median']:>10.3f}"
        )
    if comparison:
        print(f"latency reduction: {comparison['fixed_latency_reduction_percent']:.2f}%")
    print(f"output allclose: {report['validation']['all_outputs_close']}")
    print(f"all CINN compiler log markers found: {all_cinn_marked}")
    print(f"result: {output_path.resolve()}")

    if args.require_cinn_marker and runs["cinn"] and not all_cinn_marked:
        raise RuntimeError("one or more CINN inference runs lack compiler markers")


if __name__ == "__main__":
    main()
