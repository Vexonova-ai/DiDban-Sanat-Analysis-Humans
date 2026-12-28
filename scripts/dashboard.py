"""Launch the local DiDban video analysis dashboard."""

import argparse
from pathlib import Path

from src.pipeline.dashboard import DashboardServer, JobManager, model_status
from src.pipeline.video_runner import ModelPaths, RunOptions, VideoRunner


def main() -> None:
    """Serve a loopback-only browser UI with independent background inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--detector-weights", type=Path, default=Path("weights/yolov8n.pt"))
    parser.add_argument("--reid-weights", type=Path, default=Path("weights/osnet_x1_0_msmt17.pth"))
    parser.add_argument("--reid-model", default="osnet_x1_0")
    parser.add_argument("--output", type=Path, default=Path("outputs/dashboard"))
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.yaml"))
    args = parser.parse_args()
    try:
        options = RunOptions.from_yaml(args.config)
    except (OSError, ValueError) as error:
        parser.error(f"Cannot load pipeline configuration: {error}")
    models = ModelPaths(args.detector_weights, args.reid_weights, args.reid_model)
    manager = JobManager(args.output, VideoRunner(models), options)
    server = DashboardServer(args.port, manager, model_status(models, options))
    print(f"DiDban dashboard: {server.origin}", flush=True)
    print("Videos and results stay local. Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        manager.cancel.set()
    finally:
        server.server_close()
        if manager.thread is not None:
            manager.thread.join()
        for warning in manager.cleanup_uploads():
            print(warning, flush=True)


if __name__ == "__main__":
    main()
