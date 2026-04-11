"""Tests for the ROS2 node helper (pure-Python path only).

We do NOT import rclpy here — the node file is importable on a plain host.
"""

from dataclasses import dataclass

from anima_whippet.ros2_node import DetectionRecord, detections_from_ultralytics


@dataclass
class _FakeBoxes:
    xywh: list[list[float]]
    conf: list[float]
    cls: list[int]


@dataclass
class _FakeResult:
    boxes: _FakeBoxes | None


def test_detections_from_ultralytics_returns_records():
    result = _FakeResult(
        boxes=_FakeBoxes(
            xywh=[[10.0, 20.0, 30.0, 40.0], [5.0, 5.0, 6.0, 7.0]],
            conf=[0.91, 0.42],
            cls=[3, 0],
        )
    )
    records = detections_from_ultralytics(result)
    assert len(records) == 2
    assert records[0] == DetectionRecord(3, 0.91, 10.0, 20.0, 30.0, 40.0)
    assert records[1].class_id == 0
    assert records[1].score == 0.42


def test_detections_from_ultralytics_handles_empty():
    result = _FakeResult(boxes=None)
    assert detections_from_ultralytics(result) == []


def test_detections_from_ultralytics_uses_tolist_when_available():
    class TensorLike:
        def __init__(self, data):
            self._data = data

        def tolist(self):
            return self._data

    result = _FakeResult(
        boxes=_FakeBoxes(
            xywh=TensorLike([[1.0, 2.0, 3.0, 4.0]]),  # type: ignore[arg-type]
            conf=TensorLike([0.5]),  # type: ignore[arg-type]
            cls=TensorLike([2]),  # type: ignore[arg-type]
        )
    )
    records = detections_from_ultralytics(result)
    assert len(records) == 1
    assert records[0].class_id == 2
