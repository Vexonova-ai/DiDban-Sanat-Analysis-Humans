"""Check graph selection without requiring a CUDA runtime in lightweight CI."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from src.cuda_replay import CudaReplay


def test_replay_stays_off_for_cpu_and_explicit_opt_out(monkeypatch):
    assert CudaReplay.prepare(SimpleNamespace(is_cuda=False), None) is None
    monkeypatch.setenv("DIDBAN_CUDA_GRAPHS", "off")
    assert CudaReplay.prepare(SimpleNamespace(is_cuda=True), None) is None


def test_graph_rejects_changed_shape_device_dtype_or_layout():
    graph = object.__new__(CudaReplay)
    layout = dict(shape=(2, 2), dtype="float", device="cuda", stride=lambda: (2, 1))
    graph.input = SimpleNamespace(**layout)
    assert graph.matches(SimpleNamespace(**layout))
    for change in (
        dict(shape=(3, 2)),
        dict(dtype="half"),
        dict(device="cuda:1"),
        dict(stride=lambda: (1, 2)),
    ):
        assert not graph.matches(SimpleNamespace(**(layout | change)))


@pytest.mark.parametrize("case", ["memory", "unsupported", "mismatch", "slower", "faster"])
def test_graph_admission_requires_memory_correctness_and_speed(monkeypatch, case):
    torch = pytest.importorskip("torch")
    monkeypatch.delenv("DIDBAN_CUDA_GRAPHS", raising=False)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    free = (1 if case == "memory" else 4) * 1024**3
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (free, 6 * 1024**3))
    stream = SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    sample = SimpleNamespace(is_cuda=True, device="cuda", dtype=torch.float32)
    monkeypatch.setattr(torch, "zeros_like", lambda _: 0)
    monkeypatch.setattr(torch, "ones_like", lambda _: 1)
    monkeypatch.setattr(torch, "equal", lambda x, y: x == y)
    clock = iter([0, 10, 10, 21 if case == "slower" else 12] * 3)
    monkeypatch.setattr("src.cuda_replay.perf_counter", lambda: next(clock))

    class Candidate(CudaReplay):
        def __init__(self, sample, forward):
            assert case != "memory"
            if case == "unsupported":
                raise RuntimeError("Capture unavailable")

        def __call__(self, value):
            return 2 if case == "mismatch" and value == 1 else value

    assert (Candidate.prepare(sample, lambda value: value) is not None) == (case == "faster")


def test_cuda_replay_consumes_new_inputs_and_clears_session_data():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    with torch.inference_mode():
        sample = torch.zeros((1, 3, 16, 16), device="cuda")
        graph = CudaReplay(sample, torch.square)
        for value in (2.0, 5.0, -1.0):
            current = torch.full_like(sample, value)
            assert torch.equal(graph(current), current.square())
        graph.clear()
        assert torch.equal(graph.input, sample)
        assert torch.equal(graph.output, sample)


@pytest.mark.parametrize("failure", ["layout", "launch"])
def test_detector_retries_same_input_eagerly_and_disables_replay(monkeypatch, failure):
    pytest.importorskip("ultralytics")
    from ultralytics.models.yolo.detect import DetectionPredictor

    from src.detection.replay_predictor import ReplayPredictor

    class FailedReplay:
        def matches(self, value):
            return failure == "launch"

        def __call__(self, value):
            assert failure == "launch"
            raise RuntimeError("Replay failed")

    predictor = object.__new__(ReplayPredictor)
    predictor.first_packet = False
    predictor.replay = FailedReplay()
    image = object()
    monkeypatch.setattr(DetectionPredictor, "inference", lambda self, image: image)
    assert predictor.inference(image) is image
    assert predictor.replay is None
    assert predictor.inference(image) is image
