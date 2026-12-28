"""Run reproducible headless sequential/threaded comparisons and save a JSON report."""

import json
import signal
import sys
from threading import Event
from uuid import uuid4

from scripts.analyze_video import build_parser, load_run_options
from src.pipeline.benchmark import BenchmarkOptions, BenchmarkRunner


def main(argv: list[str] | None = None) -> int:
    """Validate settings, run repeated trials, and report actual comparable rates."""
    parser = build_parser(benchmark=True)
    parser.add_argument("--repeats", type=int, default=3, help="Measured trials per execution mode")
    parser.add_argument("--warmup-frames", type=int, default=30, help="Warm-up prefix per trial")
    parser.add_argument(
        "--sample-interval", type=float, default=1.0, help="Resource sampling seconds"
    )
    parser.add_argument(
        "--synchronize-cuda",
        action="store_true",
        help="Synchronize GPU around inference stage calls",
    )
    args = parser.parse_args(argv)
    try:
        models, options = load_run_options(args)
        benchmark = BenchmarkOptions(
            args.repeats, args.warmup_frames, args.sample_interval, args.synchronize_cuda
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    cancel = Event()
    previous_handler = signal.signal(signal.SIGINT, lambda *_: cancel.set())
    try:
        report = BenchmarkRunner(models, options, benchmark).run(
            args.video,
            args.output,
            cancel,
            lambda message: print(message, flush=True),
        )
        path = args.output / f"benchmark-{uuid4().hex}.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    except Exception as error:
        print(f"Benchmark failed: {error}", file=sys.stderr, flush=True)
        return 1
    finally:
        signal.signal(signal.SIGINT, previous_handler)
    comparison = report["comparison"]
    for trial in report["trials"]:
        if trial.get("error"):
            print(f"{trial['mode']} trial failed: {trial['error']}", file=sys.stderr)
        for phase in ("warmup", "measurement"):
            run = trial.get(phase)
            if run and run["state"] == "failed":
                print(f"{trial['mode']} {phase} failed: {run['error']}", file=sys.stderr)
    for mode, value in comparison["modes"].items():
        rate = value["processing_fps"]["p50"]
        if rate is not None:
            print(f"{mode}: {rate:.2f} median processing FPS ({value['completed_trials']} trials)")
    ratio = comparison["threaded_speedup_ratio"]
    if ratio is not None:
        print(f"Threaded/sequential median processing FPS ratio: {ratio:.3f}x")
    else:
        print("Comparison unavailable: " + "; ".join(comparison["ineligibility_reasons"]))
    print(f"Benchmark report: {path}")
    return {"completed": 0, "cancelled": 130, "failed": 1}[report["state"]]


if __name__ == "__main__":
    raise SystemExit(main())
