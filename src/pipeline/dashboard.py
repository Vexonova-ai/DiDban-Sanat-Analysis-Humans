"""Loopback-only dashboard service with streamed uploads and one inference job."""

import copy
import importlib.util
import json
import mimetypes
import os
import re
import secrets
from collections import deque
from contextlib import suppress
from dataclasses import asdict, replace
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryFile
from threading import Event, Lock, Thread
from urllib.parse import parse_qs, urlparse
from uuid import uuid4
from zipfile import ZipFile

from src.detection.live_video_reader import LiveSource
from src.pipeline.configuration import LIVE_RETENTION_OFF, runtime_hardware
from src.pipeline.person_explorer import InvalidManifest, PersonExplorer, open_file, session_summary
from src.pipeline.preview import PreviewFrame, PreviewStore
from src.pipeline.profiling import RunProfiler
from src.pipeline.resources import ResourceSampler
from src.pipeline.video_runner import (
    ModelPaths,
    RunOptions,
    VideoRunner,
    failure_termination_reason,
)

MAX_UPLOAD = 512 * 1024 * 1024
MAX_LIVE_JOBS = 8
STATIC = Path(__file__).with_name("dashboard.html")
LOCALE_SCRIPT = STATIC.with_name("dashboard_fa.js")
PERSIAN_FONT = STATIC.parent / "fonts" / "vazirmatn.woff2"
EXPLORER_SCRIPT = STATIC.with_name("person_explorer.js")
RUN_FIELDS = (
    "max_frames",
    "device",
    "detector_precision",
    "output_width",
    "export_video",
    "save_masks",
    "save_crops",
    "save_overlays",
    "save_preview",
    "retain_uploads",
    "preview_max_side",
    "preview_fps",
    "video_format",
    "video_encoder",
    "draw_boxes",
    "draw_masks",
    "mask_opacity",
)

# Legacy API options. The dashboard uses RunOptions defaults and explicit retention.
PROCESSING_PRESETS = {
    "performance": {
        "export_video": False,
        "save_masks": False,
        "save_crops": False,
        "save_overlays": False,
        "save_preview": False,
        "retain_uploads": False,
        "preview_max_side": 640,
        "preview_fps": 0,
        "draw_boxes": True,
        "draw_masks": True,
        "mask_opacity": 0.55,
    },
    "visual": {
        "export_video": False,
        "save_masks": False,
        "save_crops": True,
        "save_overlays": True,
        "save_preview": True,
        "retain_uploads": False,
        "preview_max_side": 960,
        "preview_fps": 4,
        "draw_boxes": True,
        "draw_masks": True,
        "mask_opacity": 0.55,
    },
    "full_export": {
        "export_video": True,
        "save_masks": True,
        "save_crops": True,
        "save_overlays": True,
        "save_preview": True,
        "retain_uploads": False,
        "preview_max_side": 960,
        "preview_fps": 2,
        "video_format": "mp4",
        "video_encoder": "auto",
        "draw_boxes": True,
        "draw_masks": True,
        "mask_opacity": 0.55,
    },
}


def model_status(models: ModelPaths, options: RunOptions | None = None) -> list[dict]:
    """Check local prerequisites without downloading or allocating model tensors."""
    options = options or RunOptions()
    packages = ["torch", "torchvision", "ultralytics", "cv2", "trackers"]
    if options.use_reid:
        packages.append("torchreid")
    if options.fashion_enabled:
        packages.append("transformers")
    runtime = all(importlib.util.find_spec(name) for name in packages)
    cached = False
    if options.fashion_enabled and importlib.util.find_spec("huggingface_hub"):
        from huggingface_hub import try_to_load_from_cache

        def exists(name: str) -> bool:
            path = try_to_load_from_cache(
                models.fashion_model, name, revision=models.fashion_revision
            )
            return isinstance(path, str) and Path(path).is_file()

        cached = (
            exists("config.json")
            and exists("preprocessor_config.json")
            and (exists("model.safetensors") or exists("pytorch_model.bin"))
        )
    return [
        {
            "name": "Person detection",
            "detail": "YOLO local checkpoint",
            "ready": models.detector.is_file(),
        },
        {
            "name": "Appearance tracking",
            "detail": "OSNet local checkpoint" if options.use_reid else "ByteTrack only",
            "ready": not options.use_reid or models.reid.is_file(),
            "enabled": options.use_reid,
        },
        {
            "name": "Clothing analysis",
            "detail": "SegFormer cached checkpoint" if options.fashion_enabled else "Disabled",
            "ready": not options.fashion_enabled or cached,
            "enabled": options.fashion_enabled,
        },
        {"name": "Inference runtime", "detail": "Local Python environment", "ready": runtime},
    ]


class JobManager:
    """Serialize inference work and protect immutable status snapshots."""

    def __init__(self, root: Path, runner: object, defaults: RunOptions | None = None) -> None:
        self.root, self.runner = root.resolve(), runner
        self.root.mkdir(parents=True, exist_ok=True)
        self.explorer = PersonExplorer(self.root)
        self.defaults = defaults or RunOptions()
        self.lock = Lock()
        self.uploads: dict[str, Path] = {}
        self.jobs: dict[str, dict] = {}
        self._live_jobs: deque[str] = deque()
        self.cancel = Event()
        self.thread: Thread | None = None
        self._preview_job: str | None = None
        self._preview_store = PreviewStore()
        self._telemetry: tuple[str, RunProfiler, ResourceSampler] | None = None

    def register(self, path: Path) -> str:
        """Register only uploads created by this server."""
        key = uuid4().hex
        with self.lock:
            self.uploads[key] = path
        return key

    def start(
        self, upload: str | LiveSource, options: RunOptions, *, preview_requested: bool = False
    ) -> str:
        """Schedule an explicit source while preserving the single-job boundary."""
        with self.lock:
            if (
                self.thread is not None
                and self.thread.is_alive()
                and self._preview_job is not None
                and self.jobs[self._preview_job]["state"] == "running"
            ):
                raise ValueError("An analysis is already running. Stop it or wait for completion.")
            if isinstance(upload, LiveSource):
                video = upload
            else:
                if upload not in self.uploads:
                    raise ValueError("Upload a video before starting analysis")
                video = self.uploads[upload]
            key = uuid4().hex
            self.jobs[key] = {
                "id": key,
                "state": "running",
                "phase": "Preparing analysis",
                "frames": 0,
                "people": 0,
                "confirmed": 0,
                "active_tracks": 0,
                "pending_tracks": 0,
                "analyzed": 0,
                "results": [],
                "gallery": [],
                "elapsed": 0,
                "processing_fps": 0,
                "options": asdict(options),
            }
            if isinstance(video, LiveSource):
                self.jobs[key].update(source_kind=video.kind, source_state="connecting")
            cancel = Event()
            preview_store = PreviewStore(demand_driven=True)
            if preview_requested:
                preview_store.request_preview()
            thread = Thread(
                target=self._run,
                args=(key, video, options, preview_store, cancel),
            )
            try:
                thread.start()
            except RuntimeError as error:
                del self.jobs[key]
                raise ValueError("Cannot start an analysis worker") from error
            self.cancel, self.thread = cancel, thread
            self._preview_job, self._preview_store = key, preview_store
            if isinstance(video, LiveSource):
                self._live_jobs.append(key)
                if len(self._live_jobs) > MAX_LIVE_JOBS:
                    del self.jobs[self._live_jobs.popleft()]
            return key

    def _run(
        self,
        key: str,
        video: Path | LiveSource,
        options: RunOptions,
        preview_store: PreviewStore,
        cancel: Event,
    ) -> None:
        def emit(values: dict) -> None:
            if isinstance(self.runner, VideoRunner) and "results" in values:
                with self.lock:
                    same_results = len(values["results"]) == len(self.jobs[key]["results"])
                if same_results:
                    values = {name: value for name, value in values.items() if name != "results"}
            detached = copy.deepcopy(values)
            with self.lock:
                job = self.jobs[key]
                job.update(detached)
                if cancel.is_set() and self.jobs[key]["state"] == "running":
                    self.jobs[key]["phase"] = "Stopping after current inference"

        profiler = None
        try:
            if isinstance(self.runner, VideoRunner):
                profiler = RunProfiler(detailed=not isinstance(video, LiveSource))
                # Sample the system and physical GPUs without resetting CUDA allocator peaks.
                with ResourceSampler(
                    "auto", interval=options.resource_sample_interval, wait_for_first=False
                ) as sampler:
                    with self.lock:
                        self._telemetry = (key, profiler, sampler)
                    result = self.runner.run(
                        video,
                        self.root / key,
                        options,
                        emit,
                        cancel,
                        preview_store=preview_store,
                        profiler=profiler,
                    )
            else:
                result = self.runner.run(
                    video, self.root / key, options, emit, cancel, preview_store=preview_store
                )
        except BaseException as error:
            result = {
                "state": "failed",
                "phase": "Analysis failed",
                "termination_reason": failure_termination_reason(profiler),
                "error": str(error) or type(error).__name__,
            }
        if isinstance(video, Path) and not options.retain_uploads:
            try:
                result["upload_retained"] = not self._discard_upload(video)
            except OSError as error:
                result["upload_retained"] = True
                result["retention_warning"] = f"Could not remove the uploaded video: {error}"
        if not options.save_preview:
            preview_store.clear()
        with self.lock:
            if self._telemetry is not None and self._telemetry[0] == key:
                _, profiler, sampler = self._telemetry
                result.update(
                    telemetry=profiler.live(),
                    resources=sampler.latest(),
                    runtime_profile=profiler.report(),
                    resource_profile=sampler.report(),
                )
                self._telemetry = None
        self.explorer.remember(key)
        emit(result)

    def explorer_jobs(self) -> list[tuple[str, str]]:
        """Read job IDs and states without copying live analysis records."""
        with self.lock:
            return [(key, job["state"]) for key, job in self.jobs.items()]

    def explorer_gallery(self, key: str) -> tuple[str | None, list]:
        """Get the published gallery snapshot. Emit replaces its lists instead of mutating them."""
        with self.lock:
            job = self.jobs.get(key, {})
            return job.get("state"), job.get("gallery", job.get("results", []))

    def explorer_summary(self, key: str) -> dict:
        """Read metadata for a dashboard card without copying gallery records."""
        with self.lock:
            job = self.jobs.get(key)
            if job is not None:
                summary = session_summary(job)
                return {"source_kind": "file", **summary}
        return self.explorer.saved_summary(key)

    def _discard_upload(self, path: Path) -> bool:
        """Remove only server-generated upload files and revoke their registration."""
        if path.parent.resolve() != (self.root / "uploads").resolve() or not re.fullmatch(
            r"[a-f0-9]{32}\.video", path.name
        ):
            return False
        path.unlink(missing_ok=True)
        with self.lock:
            for key in [key for key, registered in self.uploads.items() if registered == path]:
                del self.uploads[key]
        return True

    def cleanup_uploads(self) -> list[str]:
        """Remove unused registered uploads at shutdown when retention is disabled."""
        warnings = []
        if not self.defaults.retain_uploads:
            with self.lock:
                uploads = list(self.uploads.values())
            for path in uploads:
                try:
                    self._discard_upload(path)
                except OSError as error:
                    warnings.append(f"Could not remove uploaded video: {error}")
        return warnings

    def snapshot(
        self, key: str, *, gallery_from: int | None = None, preview_requested: bool = False
    ) -> dict:
        """Return a detached snapshot so readers cannot mutate running state."""
        with self.lock:
            if key not in self.jobs:
                raise KeyError(key)
            # Nested values are replaced, never edited in place by the producer.
            job = self.jobs[key].copy()
            telemetry = self._telemetry if self._telemetry and self._telemetry[0] == key else None
            preview_store = self._preview_store if key == self._preview_job else None
        if gallery_from is None:
            status = copy.deepcopy(job)
        else:
            gallery = job.get("gallery", job["results"])
            offset = min(gallery_from, len(gallery))
            status = copy.deepcopy(
                {
                    name: value
                    for name, value in job.items()
                    if name not in {"results", "gallery", "confirmations"}
                }
            )
            status.update(
                gallery=copy.deepcopy(gallery[offset:]),
                gallery_offset=offset,
                gallery_total=len(gallery),
            )
        if telemetry is not None:
            _, profiler, sampler = telemetry
            status.update(telemetry=profiler.live(), resources=copy.deepcopy(sampler.latest()))
        if preview_store is not None:
            if preview_requested and job["state"] == "running":
                preview_store.request_preview()
            latest = preview_store.snapshot()
            if latest is not None:
                status.update(preview="preview.jpg", preview_frame=latest.frame_id)
        return status

    def next_preview(self, key: str, after: int) -> PreviewFrame | None:
        """Renew demand and wait outside the manager lock for a newer frame."""
        with self.lock:
            if key != self._preview_job:
                raise KeyError(key)
            store = self._preview_store
        store.request_preview()
        return store.newer_than(after)

    def preview(self, key: str) -> PreviewFrame:
        """Return the active job's latest image, including after it has stopped."""
        with self.lock:
            store = self._preview_store if key == self._preview_job else None
        if store is not None:
            store.request_preview()
        latest = store.snapshot() if store is not None else None
        if latest is None:
            raise KeyError(key)
        return latest

    def state(self, key: str) -> str:
        """Check artifact readiness without copying session results."""
        with self.lock:
            return self.jobs[key]["state"]

    def stop(self, key: str) -> None:
        """Request cancellation at the next inference boundary."""
        with self.lock:
            job = self.jobs[key]
            if job["state"] == "running":
                self.cancel.set()
                job["cancel_requested"] = True
                job["phase"] = "Stopping after current inference"


class DashboardServer(ThreadingHTTPServer):
    """HTTP service restricted to this machine and its own browser session."""

    def __init__(self, port: int, manager: JobManager, checks: list[dict]) -> None:
        super().__init__(("127.0.0.1", port), DashboardHandler)
        self.manager, self.checks = manager, checks
        self.token = secrets.token_urlsafe(32)
        self.origin = f"http://127.0.0.1:{self.server_port}"


class DashboardHandler(BaseHTTPRequestHandler):
    """Small JSON/file API; arbitrary local paths are never accepted from the UI."""

    server: DashboardServer

    def handle(self) -> None:
        """Treat a client closing its socket as a normal end to the HTTP exchange."""
        try:
            super().handle()
        except (ConnectionError, TimeoutError):
            pass

    def log_message(self, format: str, *args: object) -> None:
        """Keep per-second polling out of the terminal."""

    def _headers(self, code: int, content_type: str, length: int) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            (
                "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                "script-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; "
                "media-src 'self' blob:; frame-ancestors 'none'"
            ),
        )

    def _json(self, data: dict, code: int = 200) -> None:
        payload = json.dumps(data).encode()
        self._headers(code, "application/json", len(payload))
        self.end_headers()
        self.wfile.write(payload)

    def _allowed(self, write: bool = False) -> bool:
        if self.headers.get("Host") != urlparse(self.server.origin).netloc:
            return False
        if write and (
            self.headers.get("Origin") != self.server.origin
            or self.headers.get("X-Requested-With") != "DiDban"
        ):
            return False
        cookie = SimpleCookie(self.headers.get("Cookie", ""))
        value = cookie.get("didban_session")
        return value is not None and secrets.compare_digest(value.value, self.server.token)

    def do_GET(self) -> None:
        """Serve the dashboard, status snapshots and explicitly allowed artifacts."""
        path = urlparse(self.path).path
        if path == "/" and self.headers.get("Host") == urlparse(self.server.origin).netloc:
            payload = STATIC.read_bytes()
            self._headers(200, "text/html; charset=utf-8", len(payload))
            self.send_header(
                "Set-Cookie",
                (f"didban_session={self.server.token}; HttpOnly; SameSite=Strict; Path=/"),
            )
            self.end_headers()
            self.wfile.write(payload)
            return
        if not self._allowed():
            self._json({"error": "Open the local dashboard first"}, 403)
            return
        try:
            static_assets = {
                "/dashboard.css": (STATIC.with_suffix(".css"), "text/css; charset=utf-8"),
                "/bina_sanat_veera_logo.jpg": (
                    STATIC.with_name("bina_sanat_veera_logo.jpg"),
                    "image/jpeg",
                ),
                "/dashboard_fa.js": (LOCALE_SCRIPT, "text/javascript; charset=utf-8"),
                "/person_explorer.js": (EXPLORER_SCRIPT, "text/javascript; charset=utf-8"),
                "/fonts/vazirmatn.woff2": (PERSIAN_FONT, "font/woff2"),
            }
            if path in static_assets:
                asset, content_type = static_assets[path]
                payload = asset.read_bytes()
                self._headers(200, content_type, len(payload))
                self.end_headers()
                self.wfile.write(payload)
            elif path.startswith("/api/explorer/"):
                self._explorer(path)
            elif path == "/api/health":
                defaults = self.server.manager.defaults
                self._json(
                    {
                        "checks": self.server.checks,
                        "max_upload_mb": MAX_UPLOAD // 1024**2,
                        "device": defaults.device,
                        "defaults": {field: getattr(defaults, field) for field in RUN_FIELDS},
                        "presets": PROCESSING_PRESETS,
                        "confirmation_frames": defaults.confirmation_frames,
                    }
                )
            elif path == "/api/hardware":
                self._json(runtime_hardware())
            elif re.fullmatch(r"/api/jobs/[a-f0-9]{32}", path):
                query = parse_qs(urlparse(self.path).query, keep_blank_values=True)
                offset = query.get("gallery_from")
                interest = query.get("preview", ["0"])
                if offset is not None and (
                    len(offset) != 1 or not re.fullmatch(r"\d{1,9}", offset[0])
                ):
                    self._json({"error": "Invalid gallery offset"}, 400)
                    return
                if interest not in (["0"], ["1"]):
                    self._json({"error": "Invalid preview interest"}, 400)
                    return
                self._json(
                    self.server.manager.snapshot(
                        path.rsplit("/", 1)[1],
                        gallery_from=int(offset[0]) if offset else None,
                        preview_requested=interest == ["1"],
                    )
                )
            elif re.fullmatch(
                r"/artifacts/[a-f0-9]{32}/(preview\.jpg|annotated\.(webm|avi|mp4)|report\.json|results\.zip|persons\.json|persons\.csv|categories\.csv|aggregates\.csv|person-\d+(-source)?\.jpg|records/[0-9]+/[0-9]+/person(-overlay)?\.jpg)",
                path,
            ):
                _, _, key, name = path.split("/", 3)
                if name == "preview.jpg":
                    after = parse_qs(urlparse(self.path).query, keep_blank_values=True).get("after")
                    if after is None:
                        self._preview_response(self.server.manager.preview(key))
                    elif len(after) != 1 or not re.fullmatch(r"-1|[0-9]{1,9}", after[0]):
                        self._json({"error": "Invalid preview offset"}, 400)
                    else:
                        preview = self.server.manager.next_preview(key, int(after[0]))
                        if preview is None:
                            self.send_response(204)
                            self.end_headers()
                        else:
                            self._preview_response(preview)
                else:
                    state = self.server.manager.state(key)
                    if (
                        name
                        in {
                            "annotated.webm",
                            "annotated.avi",
                            "annotated.mp4",
                            "persons.json",
                            "persons.csv",
                            "categories.csv",
                            "aggregates.csv",
                            "report.json",
                            "results.zip",
                        }
                        and state == "running"
                    ):
                        raise FileNotFoundError(name)
                    self._file(f"{key}/{name}")
            else:
                self._json({"error": "Not found"}, 404)
        except (KeyError, FileNotFoundError):
            self._json({"error": "Not found"}, 404)

    def _explorer(self, path: str) -> None:
        """Serve paginated metadata and files from a known person's declared artifacts."""
        match = re.fullmatch(
            r"/api/explorer/sessions(?:/([a-f0-9]{32})/persons(?:/([0-9]{1,15})(?:/(file|zip))?)?)?",
            path,
        )
        if match is None:
            raise FileNotFoundError
        key, pid, resource = match.groups()
        query = parse_qs(urlparse(self.path).query, keep_blank_values=True)
        manager = self.server.manager
        explorer = manager.explorer
        cards = query.get("cards") == ["1"]
        try:
            offset = query.get("offset", ["0"])
            term = query.get("q", [""])
            category = query.get("category", [""])
            if (
                len(offset) != 1
                or not re.fullmatch(r"[0-9]{1,9}", offset[0])
                or len(term) != 1
                or len(term[0]) > 32
                or len(category) != 1
                or len(category[0]) > 128
            ):
                self._json({"error": "Invalid explorer filter or page."}, 400)
                return
            if key is None:
                page = explorer.sessions(
                    manager.explorer_jobs(),
                    int(offset[0]),
                    refresh=query.get("refresh") == ["1"],
                )
                if cards:
                    for entry in page["sessions"]:
                        entry.update(manager.explorer_summary(entry["id"]))
                self._json(page)
                return
            state, rows = manager.explorer_gallery(key)
            session = explorer.session(key, state, rows)
            if pid is None:
                page = explorer.people(session, term[0], category[0], int(offset[0]))
                if cards:
                    page["cards"] = explorer.cards(key, session, page["persons"])
                self._json(page)
                return
            detail = explorer.person(key, session, int(pid))
            files = detail["files"]
            if resource is None:
                for item in files:
                    item["available"] = explorer.available(key, item["path"])
                self._json(detail)
                return
            directory = explorer.directory(key)
            if resource == "zip":
                self._person_zip(directory, pid, files)
                return
            relative = query.get("path", [])
            if len(relative) != 1 or relative[0] not in {item["path"] for item in files}:
                raise FileNotFoundError
            indexed = next(item["kind"] for item in files if item["path"] == relative[0])
            self._person_file(
                directory,
                relative[0],
                query.get("thumbnail") == ["1"],
                indexed=indexed in ("parsing", "mask"),
            )
        except InvalidManifest as error:
            self._json({"error": str(error)}, 422)
        except ConnectionError:
            raise
        except OSError:
            self._json({"error": "The requested session artifact is unavailable."}, 404)

    def _person_file(
        self, directory: Path, relative: str, thumbnail: bool, *, indexed: bool = False
    ) -> None:
        with open_file(directory, relative) as stream:
            content_type = mimetypes.guess_type(relative)[0] or "application/octet-stream"
            length = os.fstat(stream.fileno()).st_size
            if thumbnail and content_type.startswith("image/"):
                import cv2
                import numpy as np

                if length > 32 * 1024**2:
                    raise FileNotFoundError
                try:
                    image = cv2.imdecode(
                        np.frombuffer(stream.read(), dtype=np.uint8), cv2.IMREAD_UNCHANGED
                    )
                except cv2.error as error:
                    raise FileNotFoundError from error
                if image is None:
                    raise FileNotFoundError
                height, width = image.shape[:2]
                scale = min(1.0, 320 / max(height, width))
                if scale < 1:
                    image = cv2.resize(
                        image,
                        (max(1, round(width * scale)), max(1, round(height * scale))),
                        interpolation=cv2.INTER_NEAREST if indexed else cv2.INTER_AREA,
                    )
                ok, data = cv2.imencode(".png", image)
                if not ok:
                    raise FileNotFoundError
                self._headers(200, "image/png", data.nbytes)
                self.end_headers()
                self.wfile.write(memoryview(data))
                return
            self._headers(200, content_type, length)
            self.end_headers()
            copyfileobj(stream, self.wfile, 128 * 1024)

    def _person_zip(self, directory: Path, person_id: str, files: list[dict]) -> None:
        slot = self.server.manager.explorer.archive_slot
        if not slot.acquire(blocking=False):
            self._json(
                {"error": "Another person export is being prepared. Try again shortly."}, 429
            )
            return
        try:
            with TemporaryFile() as output:
                with ZipFile(output, "w") as archive:
                    for item in files:
                        name = item["path"]
                        try:
                            with (
                                open_file(directory, name) as source,
                                archive.open(name, "w") as dest,
                            ):
                                copyfileobj(source, dest, 128 * 1024)
                        except FileNotFoundError:
                            continue
                    if not archive.namelist():
                        raise FileNotFoundError
                self._headers(200, "application/zip", output.tell())
                self.send_header(
                    "Content-Disposition", f'attachment; filename="person-{person_id}.zip"'
                )
                self.end_headers()
                output.seek(0)
                copyfileobj(output, self.wfile, 128 * 1024)
        finally:
            slot.release()

    def _range(self, size: int) -> tuple[int, int, int] | None:
        start, end, code = 0, size - 1, 200
        requested = self.headers.get("Range")
        if requested:
            match = re.fullmatch(r"bytes=(\d+)-(\d*)", requested)
            if not match:
                self._json({"error": "Unsupported range"}, 416)
                return None
            start = int(match[1])
            end = min(int(match[2]) if match[2] else end, end)
            if start > end:
                self._json({"error": "Range outside file"}, 416)
                return None
            code = 206
        return start, end, code

    def _preview_response(self, preview: PreviewFrame) -> None:
        # A slow client holds only its immutable snapshot, never a publisher lock.
        self.connection.settimeout(5)
        size = len(preview.jpeg)
        byte_range = self._range(size)
        if byte_range is None:
            return
        start, end, code = byte_range
        self._headers(code, "image/jpeg", end - start + 1)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("X-Preview-Frame", str(preview.frame_id))
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        self.wfile.write(memoryview(preview.jpeg)[start : end + 1])

    def _file(self, relative: str) -> None:
        with open_file(self.server.manager.root, relative) as stream:
            size = os.fstat(stream.fileno()).st_size
            byte_range = self._range(size)
            if byte_range is None:
                return
            start, end, code = byte_range
            self._headers(
                code,
                mimetypes.guess_type(relative)[0] or "application/octet-stream",
                end - start + 1,
            )
            self.send_header("Accept-Ranges", "bytes")
            if code == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            if relative.endswith(".zip"):
                self.send_header("Content-Disposition", 'attachment; filename="didban-results.zip"')
            self.end_headers()
            stream.seek(start)
            remaining = end - start + 1
            while remaining:
                chunk = stream.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def do_POST(self) -> None:
        """Stream uploads and validate run configuration before scheduling inference."""
        if not self._allowed(write=True):
            self._json({"error": "Request must originate from the local dashboard"}, 403)
            # Closing a Windows socket with an unread small body can reset the 403.
            length = self.headers.get("Content-Length", "")
            if re.fullmatch(r"[0-9]{1,4}", length) and 0 < int(length) <= 4096:
                with suppress(OSError):
                    self.connection.settimeout(0.1)
                    self.rfile.read(int(length))
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_UPLOAD:
                raise ValueError("Choose a nonempty video smaller than 512 MB")
            if self.path == "/api/uploads":
                self.connection.settimeout(120)
                folder = self.server.manager.root / "uploads"
                folder.mkdir(exist_ok=True)
                path = folder / (uuid4().hex + ".video")
                try:
                    with path.open("xb") as stream:
                        remaining = length
                        while remaining:
                            chunk = self.rfile.read(min(1024 * 1024, remaining))
                            if not chunk:
                                raise ValueError("Upload interrupted; select the video again")
                            stream.write(chunk)
                            remaining -= len(chunk)
                except Exception:
                    path.unlink(missing_ok=True)
                    raise
                self._json({"upload_id": self.server.manager.register(path)})
                return
            if length > 4096:
                raise ValueError("Request is too large")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("Expected an object")
            if self.path == "/api/jobs":
                if not all(check["ready"] for check in self.server.checks):
                    raise ValueError("Model setup is incomplete. See the readiness panel.")
                defaults = self.server.manager.defaults
                preset = data.get("preset", "custom")
                if not isinstance(preset, str) or (
                    preset != "custom" and preset not in PROCESSING_PRESETS
                ):
                    raise ValueError("Unknown processing preset")
                overrides = PROCESSING_PRESETS.get(preset, {}) | {
                    field: data[field] for field in RUN_FIELDS if field in data
                }
                source = data.get("source")
                selection = data.get("upload_id")
                if source is not None:
                    if selection is not None or not isinstance(source, dict):
                        raise ValueError("Choose exactly one video source.")
                    if source.get("type") == "camera" and type(source.get("index")) is int:
                        selection = LiveSource(source["index"])
                    elif source.get("type") == "stream" and isinstance(source.get("url"), str):
                        selection = LiveSource(source["url"])
                    else:
                        raise ValueError(
                            "Choose a camera index or an RTSP, HTTP, or HTTPS stream URL."
                        )
                    for field in LIVE_RETENTION_OFF:
                        overrides[field] = (
                            data.get(field, False) if field != "retain_uploads" else False
                        )
                options = replace(defaults, **overrides)
                preview_requested = data.get("preview", False)
                if type(preview_requested) is not bool:
                    raise ValueError("Preview interest must be Boolean")
                self._json(
                    {
                        "id": self.server.manager.start(
                            selection, options, preview_requested=preview_requested
                        )
                    },
                    202,
                )
            elif re.fullmatch(r"/api/jobs/[a-f0-9]{32}/cancel", self.path):
                self.server.manager.stop(self.path.split("/")[3])
                self._json({"ok": True})
            else:
                self._json({"error": "Not found"}, 404)
        except (ValueError, KeyError, TypeError) as error:
            self._json({"error": str(error)}, 400)
        except (ConnectionError, TimeoutError):
            return
        except OSError:
            self._json({"error": "Cannot save the upload; check local disk space"}, 500)
