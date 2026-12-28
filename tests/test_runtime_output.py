from __future__ import annotations

import queue
import sys
import threading
import time
from types import SimpleNamespace

import pytest
from app_runtime.runtime_output import (
    CudaVulkanOutputAdapter,
    RocmVulkanOutputAdapter,
    VulkanRuntimeOutputConsumer,
)
from viewer.vulkan_context import VulkanTimelineTimeout


def test_cuda_runtime_ready_event_uses_gpu_wait_without_host_sync():
    waits = []
    event = SimpleNamespace(wait=lambda: waits.append("gpu"))
    adapter = object.__new__(CudaVulkanOutputAdapter)
    adapter.backend_name = "cuda"

    adapter._wait_for_runtime_cuda_event(
        SimpleNamespace(cuda_ready_event=event),
        SimpleNamespace(device=None),
    )

    assert waits == ["gpu"]


def test_rocm_runtime_ready_event_is_not_touched_by_cuda_wait():
    waits = []
    event = SimpleNamespace(wait=lambda: waits.append("unexpected"))
    adapter = object.__new__(CudaVulkanOutputAdapter)
    adapter.backend_name = "rocm"

    adapter._wait_for_runtime_cuda_event(
        SimpleNamespace(cuda_ready_event=event),
        SimpleNamespace(device=None),
    )

    assert waits == []


def test_cuda_consumer_release_discards_cpu_lease_after_device_loss():
    calls = []

    class LostContext:
        device_lost = True

        @staticmethod
        def release_external_image_from_sampling(*_args, **_kwargs):
            raise AssertionError("dead Vulkan device must not be accessed")

    adapter = object.__new__(CudaVulkanOutputAdapter)
    adapter.presenter = SimpleNamespace(vulkan=LostContext())
    adapter._released_source_frames = set()
    adapter._source_frames = {7: (SimpleNamespace(), SimpleNamespace(), 0)}
    adapter._prepared_source_eyes = {(7, 0), (7, 1)}
    adapter.release_frame = lambda frame_id: calls.append(frame_id)

    adapter.release_consumer_frame(7, ("left", "right"))

    assert calls == [7]
    assert adapter._prepared_source_eyes == set()
    assert adapter._source_frames == {}
    assert adapter._released_source_frames == {7}


def test_cuda_consumer_release_uses_filament_completion_timeline_once():
    submissions = []

    class Context:
        device_lost = False

        @staticmethod
        def release_external_image_from_sampling(resource, **kwargs):
            submissions.append((resource, kwargs))
            return 40 + len(submissions)

    adapter = object.__new__(CudaVulkanOutputAdapter)
    adapter.presenter = SimpleNamespace(vulkan=Context())
    adapter._released_source_frames = set()
    adapter._prepared_source_eyes = {(7, 0), (7, 1)}
    adapter._release_signaled = set()
    adapter.left_release_values = [2]
    adapter.right_release_values = [4]
    adapter._source_frames = {
        7: (
            SimpleNamespace(resource="left"),
            SimpleNamespace(resource="right"),
            0,
        )
    }
    adapter.left_release_semaphores = [SimpleNamespace(semaphore="left-release")]
    adapter.right_release_semaphores = [SimpleNamespace(semaphore="right-release")]
    adapter.release_frame = lambda _frame_id: None

    adapter.release_consumer_frame(7, wait_for_timeline=39)

    assert submissions == [
        (
            "left",
            {
                "wait_for_timeline": 39,
                "wait_semaphore": None,
                "signal_semaphore": "left-release",
                "signal_semaphore_value": 3,
            },
        ),
        (
            "right",
            {
                "wait_for_timeline": 39,
                "wait_semaphore": None,
                "signal_semaphore": "right-release",
                "signal_semaphore_value": 5,
            },
        ),
    ]
    assert adapter.left_release_values == [3]
    assert adapter.right_release_values == [5]


def test_cuda_consumer_release_without_prepared_eyes_needs_no_semaphore_slots():
    released = []
    adapter = object.__new__(CudaVulkanOutputAdapter)
    adapter.presenter = SimpleNamespace(vulkan=SimpleNamespace(device_lost=False))
    adapter._released_source_frames = set()
    adapter._prepared_source_eyes = set()
    adapter._release_signaled = set()
    adapter.left_release_semaphores = []
    adapter.right_release_semaphores = []
    adapter.left_release_values = []
    adapter.right_release_values = []
    adapter._source_frames = {
        7: (
            SimpleNamespace(resource="left"),
            SimpleNamespace(resource="right"),
            2,
        )
    }
    adapter.release_frame = released.append

    adapter.release_consumer_frame(7)

    assert released == [7]
    assert adapter._source_frames == {}
    assert adapter._released_source_frames == {7}


def test_cuda_synchronized_copy_tracks_vulkan_release_timeline():
    released = []
    submissions = []

    class Context:
        device_lost = False

        @staticmethod
        def release_external_image_from_sampling(resource, **kwargs):
            submissions.append((resource, kwargs))
            return 40 if resource == "left" else 42

    adapter = object.__new__(CudaVulkanOutputAdapter)
    adapter.backend_name = "cuda"
    adapter.presenter = SimpleNamespace(vulkan=Context())
    adapter._released_source_frames = set()
    adapter._prepared_source_eyes = {(7, 0), (7, 1)}
    adapter._release_signaled = set()
    adapter._cuda_release_timelines = [0]
    adapter.left_release_semaphores = []
    adapter.right_release_semaphores = []
    adapter._source_frames = {
        7: (
            SimpleNamespace(resource="left"),
            SimpleNamespace(resource="right"),
            0,
        )
    }
    adapter.release_frame = released.append

    adapter.release_consumer_frame(
        7,
        ("left-wait", "right-wait"),
        wait_for_timeline=39,
    )

    assert adapter._cuda_release_timelines == [42]
    assert released == [7]
    assert submissions == [
        (
            "left",
            {
                "wait_for_timeline": 39,
                "wait_semaphore": "left-wait",
            },
        ),
        (
            "right",
            {
                "wait_for_timeline": 39,
                "wait_semaphore": "right-wait",
            },
        ),
    ]


def test_rocm_synchronized_copy_tracks_vulkan_release_timeline():
    released = []
    submissions = []

    class Context:
        device_lost = False

        @staticmethod
        def release_external_image_from_sampling(resource, **kwargs):
            submissions.append((resource, kwargs))
            return 50 if resource == "left" else 52

    adapter = object.__new__(RocmVulkanOutputAdapter)
    adapter.backend_name = "rocm"
    adapter.presenter = SimpleNamespace(vulkan=Context())
    adapter._host_staging_enabled = False
    adapter._released_source_frames = set()
    adapter._prepared_source_eyes = {(7, 0), (7, 1)}
    adapter._release_signaled = set()
    adapter._rocm_release_timelines = [0]
    adapter._rocm_ready_timelines = {7: 39}
    adapter.left_release_semaphores = []
    adapter.right_release_semaphores = []
    adapter._source_frames = {
        7: (
            SimpleNamespace(resource="left"),
            SimpleNamespace(resource="right"),
            0,
        )
    }
    adapter.release_frame = released.append

    adapter.release_consumer_frame(7)

    assert adapter._rocm_release_timelines == [52]
    assert released == [7]
    assert len(submissions) == 2


def test_rocm_slot_claim_waits_for_slot_timeline_without_device_idle():
    waits = []
    adapter = object.__new__(RocmVulkanOutputAdapter)
    adapter.external_semaphore_enabled = False
    adapter._rocm_release_timelines = [37]
    adapter.presenter = SimpleNamespace(
        vulkan=SimpleNamespace(
            wait_for_timeline=lambda value: waits.append(value),
            wait_idle=lambda: (_ for _ in ()).throw(AssertionError("device idle is forbidden")),
        )
    )
    adapter._lease_condition = threading.Condition()
    adapter._active_leases = {}
    adapter._closed = False

    adapter._claim_slot(0, 8)

    assert waits == [37]
    assert adapter._rocm_release_timelines == [0]
    assert adapter._active_leases == {0: 8}


@pytest.mark.parametrize(
    ("ready", "completes", "expected"),
    [
        (True, True, ["left", "right", "record", "query"]),
        (False, True, ["wait_producer", "left", "right", "record", "query"]),
        (True, False, None),
    ],
)
def test_rocm_eye_copies_finish_before_vulkan_may_read(monkeypatch, ready, completes, expected):
    torch = pytest.importorskip("torch")
    from viewer.rocm_vulkan_interop import RocmVulkanImageImporter, RocmVulkanInteropError

    calls = []

    class Stream:
        cuda_stream = 7

        def __init__(self, **_kwargs):
            pass

        def wait_stream(self, _producer):
            calls.append("wait_producer")

    class Event:
        def record(self, _stream):
            calls.append("record")

        def query(self):
            calls.append("query")
            return completes

    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _device=None: None)
    importer = object.__new__(RocmVulkanImageImporter)
    importer._copy_stream = importer._copy_done = None
    importer.copy_tensor_to_buffer = lambda _tensor, target, **kwargs: (
        calls.append(target) if kwargs == {"stream": 7, "asynchronous": True} else None
    )
    eye = SimpleNamespace(device="cuda:0")

    def copy():
        importer.copy_tensors_to_buffers_and_wait(
            ((eye, "left"), (eye, "right")),
            ready_event=SimpleNamespace(query=lambda: ready),
            timeout_s=0.01,
        )

    if expected is None:
        with pytest.raises(RocmVulkanInteropError, match="did not finish"):
            copy()
    else:
        copy()
        assert calls == expected


def test_consumer_keeps_running_for_recoverable_vulkan_timeout():
    runtime_q = queue.Queue(maxsize=1)
    shutdown = threading.Event()
    stats = []

    class PresenterSink:
        output_ready = True
        vulkan = SimpleNamespace(device_lost=False)

        @staticmethod
        def submit_runtime_result(_result, _timestamp):
            raise VulkanTimelineTimeout("timeline wait expired")

    runtime_q.put((SimpleNamespace(left_eye="cuda-left", right_eye="cuda-right"), 1.0))
    consumer = VulkanRuntimeOutputConsumer(
        runtime_q=runtime_q,
        shutdown_event=shutdown,
        source_stat_inc=lambda name, amount=1, **values: stats.append((name, amount, values)),
        sink=PresenterSink(),
    )
    worker = threading.Thread(target=consumer.run)
    worker.start()
    deadline = time.monotonic() + 1.0
    while not stats:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert worker.is_alive()
    assert not shutdown.is_set()
    shutdown.set()
    worker.join(timeout=1.0)
    assert not worker.is_alive()


def test_screen_light_sample_completion_is_non_blocking_and_clamped():
    adapter = CudaVulkanOutputAdapter(None)
    adapter._screen_light_pending = (
        SimpleNamespace(tolist=lambda: [-1.0, 0.25, 12.0]),
        SimpleNamespace(query=lambda: True),
    )
    adapter._screen_light_last_submit = time.monotonic()

    adapter._update_screen_light_sample(object(), object())

    assert adapter._screen_light_rgb == (0.0, 0.25, 8.0)
    assert adapter._screen_light_pending is None


def test_consumer_rejects_non_vulkan_results_without_cpu_conversion():
    runtime_q = queue.Queue(maxsize=1)
    shutdown = threading.Event()
    stats = []
    consumer = VulkanRuntimeOutputConsumer(
        runtime_q=runtime_q,
        shutdown_event=shutdown,
        source_stat_inc=lambda name, amount=1, **values: stats.append((name, amount, values)),
    )

    assert consumer._to_output_frame((SimpleNamespace(left_eye="cuda", right_eye="cuda"), 1.0)) is None
    assert any(item[0] == "runtime_output_waiting_for_vulkan_importer" for item in stats)


def test_consumer_overwrites_stale_queue_items():
    runtime_q = queue.Queue(maxsize=2)
    shutdown = threading.Event()
    stats = []
    consumer = VulkanRuntimeOutputConsumer(
        runtime_q=runtime_q,
        shutdown_event=shutdown,
        source_stat_inc=lambda name, amount=1, **values: stats.append((name, amount, values)),
    )
    runtime_q.put((SimpleNamespace(left_eye="old", right_eye="old"), 1.0))
    runtime_q.put((SimpleNamespace(left_eye="new", right_eye="new"), 2.0))
    assert consumer._take_latest()[1] == 2.0


def test_consumer_preserves_first_frame_until_openxr_is_initialized():
    runtime_q = queue.Queue(maxsize=1)
    runtime_q.put((SimpleNamespace(left_eye="left", right_eye="right"), 1.0))
    shutdown = threading.Event()
    stats = []
    sink = SimpleNamespace(initialized=False)
    consumer = VulkanRuntimeOutputConsumer(
        runtime_q=runtime_q,
        shutdown_event=shutdown,
        source_stat_inc=lambda name, amount=1, **values: stats.append(name),
        sink=sink,
    )
    worker = threading.Thread(target=consumer.run)

    worker.start()
    deadline = time.monotonic() + 1.0
    while "runtime_output_waiting_for_openxr" not in stats:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    shutdown.set()
    worker.join(timeout=1.0)

    assert runtime_q.qsize() == 1
    assert "runtime_output_waiting_for_openxr" in stats


def test_consumer_dispatches_raw_result_to_presenter_without_local_conversion():
    runtime_q = queue.Queue(maxsize=1)
    shutdown = threading.Event()
    calls = []
    stats = []
    runtime_result = SimpleNamespace(left_eye="cuda-left", right_eye="cuda-right")

    class PresenterSink:
        output_ready = True

        def submit_runtime_result(self, result, timestamp):
            calls.append((result, timestamp))

    runtime_q.put((runtime_result, 3.5))
    consumer = VulkanRuntimeOutputConsumer(
        runtime_q=runtime_q,
        shutdown_event=shutdown,
        source_stat_inc=lambda name, amount=1, **values: stats.append(name),
        sink=PresenterSink(),
    )
    worker = threading.Thread(target=consumer.run)
    worker.start()
    deadline = time.monotonic() + 1.0
    while not calls:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    shutdown.set()
    worker.join(timeout=1.0)

    assert calls == [(runtime_result, 3.5)]
    assert "runtime_output_frames" in stats


def test_consumer_stops_cleanly_when_presenter_release_times_out():
    runtime_q = queue.Queue(maxsize=1)
    shutdown = threading.Event()
    stats = []

    class PresenterSink:
        output_ready = True
        vulkan = SimpleNamespace(device_lost=True)

        @staticmethod
        def submit_runtime_result(_result, _timestamp):
            raise RuntimeError("VkTimeout: timeline wait expired")

    runtime_q.put((SimpleNamespace(left_eye="cuda-left", right_eye="cuda-right"), 1.0))
    consumer = VulkanRuntimeOutputConsumer(
        runtime_q=runtime_q,
        shutdown_event=shutdown,
        source_stat_inc=lambda name, amount=1, **values: stats.append((name, amount, values)),
        sink=PresenterSink(),
    )
    worker = threading.Thread(target=consumer.run)
    worker.start()
    worker.join(timeout=1.0)

    assert not worker.is_alive()
    assert shutdown.is_set()
    assert any(name == "runtime_output_sink_errors" for name, _amount, _values in stats)


@pytest.mark.parametrize("direct_copy", [True, False])
def test_cross_adapter_glow_never_reads_back_mapped_vulkan_memory(monkeypatch, direct_copy):
    # A direct copy leaves the pixels in uncached Vulkan memory: reading them
    # for Glow took 1.4 s a frame, so Glow gets the CUDA tensor instead.
    event = SimpleNamespace(record=lambda _stream: None, synchronize=lambda: None)
    torch = SimpleNamespace(cuda=SimpleNamespace(Event=lambda: event, current_stream=lambda **_kwargs: None))
    monkeypatch.setitem(sys.modules, "torch", torch)
    left, right = (SimpleNamespace(shape=(2, 4, 4)) for _ in range(2))
    sources = []
    host = SimpleNamespace(upload=lambda _pixels: None, _layout=SimpleNamespace(rowPitch=16))
    adapter = object.__new__(RocmVulkanOutputAdapter)
    adapter.presenter = SimpleNamespace(_filament_glow_mode="surround", config=SimpleNamespace())
    adapter.ring_size = 1
    adapter.left_slots = adapter.right_slots = [SimpleNamespace(resource=object())]
    adapter._host_eye_slots = [(host, host)]
    adapter._host_frame_slots, adapter._source_frames = {}, {}
    adapter._released_source_frames = set()
    adapter._force_host_staging = True
    adapter._cuda_direct_host_transfer_enabled = direct_copy
    adapter.external_semaphore_enabled = False
    adapter._screen_light_rgb = (0.0, 0.0, 0.0)
    adapter._screen_light_sample_path = "none"
    adapter._ensure_slots = adapter._claim_slot = lambda *_args: None
    adapter._glow_needs_host_input = adapter._glow_environment_enabled = lambda: True
    adapter._queue_cuda_eyes_to_vulkan_host = lambda *_args, **_kwargs: (
        ("mapped-left", "mapped-right", "cuda:0") if direct_copy else None
    )
    adapter._queue_pinned_cuda_eye = lambda tensor, *, eye, **_kwargs: (f"pinned-{eye}", None)
    adapter._update_glow_gpu_source = lambda source, **_kwargs: sources.append(source) or {}
    adapter._adapter_transfer_metadata = dict
    adapter.source_image_contract = lambda _resource: {"layout": 0, "queue_family": 0}

    adapter._convert_host_staging(
        SimpleNamespace(left_eye=left, right_eye=right), frame_id=3, timestamp=1.0
    )

    assert sources == [left if direct_copy else "pinned-0"]


@pytest.mark.parametrize(("size", "rebuilt"), [((8, 4), True), ((4, 2), False)])
def test_cross_adapter_gpu_bridge_is_rebuilt_for_a_new_eye_size(size, rebuilt):
    # A size change used to drop to the host-memory copy for the whole session.
    events = []
    adapter = object.__new__(CudaVulkanOutputAdapter)
    adapter.presenter = SimpleNamespace(_drop_output_frames=lambda: events.append("drop"))
    adapter._cross_adapter_gpu_bridge = SimpleNamespace(width=4, height=2)
    adapter._cross_adapter_gpu_bridge_error = None
    adapter._lease_condition = threading.Condition()
    adapter._closed = False

    def close():
        events.append("close")
        adapter._closed = True

    adapter.close = close
    adapter._ensure_cross_adapter_gpu_bridge = lambda *_args: events.append("ensure")
    adapter._convert_cross_adapter_host_staging = lambda *_args, **_kwargs: None
    width, height = size

    adapter._convert_cross_adapter_gpu(
        None, frame_id=1, timestamp=0.0, left=None, right=None, width=width, height=height
    )

    assert events == (["drop", "close", "ensure"] if rebuilt else ["ensure"])
    assert adapter._closed is False
