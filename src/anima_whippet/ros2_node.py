"""ROS2 node for WHIPPET UAV small-target detection.

Topics:

- subscribe  ``/whippet/image``      sensor_msgs/Image   BGR8, any resolution
- publish    ``/whippet/detections`` vision_msgs/Detection2DArray
- publish    ``/whippet/latency_ms`` std_msgs/Float32

The node is defensive against two realities of the ANIMA stack:

1. ``rclpy`` is only installed inside the ROS2 Docker image, so this module
   must be importable on a plain Python host (e.g. during unit tests, CI,
   docs build) without ``rclpy`` present.
2. The YOLO26 model may take several seconds to load on CUDA; the node
   accepts a ``lazy`` policy to defer the load past ``rclpy.spin()``.

Run inside the ANIMA ROS2 jazzy container:

    ros2 run anima_whippet whippet_node --ros-args -p weights:=/models/yolo26m-uav.pt
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

try:
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image
    from std_msgs.msg import Float32
    from vision_msgs.msg import (
        BoundingBox2D,
        Detection2D,
        Detection2DArray,
        ObjectHypothesisWithPose,
    )

    _ROS_AVAILABLE = True
except ImportError:  # pragma: no cover - Python-only host path
    _ROS_AVAILABLE = False
    Node = object  # type: ignore


@dataclass
class DetectionRecord:
    class_id: int
    score: float
    cx: float
    cy: float
    w: float
    h: float


class WhippetDetectionNode(Node):  # type: ignore[misc]
    """UAV detection node. Kept importable even without rclpy."""

    def __init__(self, weights: str = "/models/yolo26m-uav.pt", lazy: bool = True):
        if not _ROS_AVAILABLE:
            raise RuntimeError(
                "rclpy is not installed — run this node inside the ANIMA ROS2 container"
            )
        super().__init__("whippet_detection")
        self.declare_parameter("weights", weights)
        self.declare_parameter("conf", 0.25)
        self.declare_parameter("iou", 0.45)
        self.weights_path = self.get_parameter("weights").value
        self.conf = float(self.get_parameter("conf").value)
        self.iou = float(self.get_parameter("iou").value)
        self.model: Any | None = None
        self.bridge: Any | None = None

        self.sub = self.create_subscription(Image, "/whippet/image", self.on_image, 10)
        self.det_pub = self.create_publisher(Detection2DArray, "/whippet/detections", 10)
        self.latency_pub = self.create_publisher(Float32, "/whippet/latency_ms", 10)

        if not lazy:
            self._load_model()

    def _load_model(self) -> None:
        if self.model is not None:
            return
        from cv_bridge import CvBridge  # type: ignore
        from ultralytics import YOLO  # type: ignore

        self.bridge = CvBridge()
        self.model = YOLO(self.weights_path)
        self.get_logger().info(f"WHIPPET loaded weights: {self.weights_path}")

    def on_image(self, msg: Image) -> None:
        self._load_model()
        assert self.bridge is not None and self.model is not None
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        t0 = time.perf_counter()
        results = self.model.predict(frame, conf=self.conf, iou=self.iou, verbose=False)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        out = Detection2DArray()
        out.header = msg.header
        if results:
            boxes = getattr(results[0], "boxes", None)
            if boxes is not None:
                xywh = boxes.xywh.cpu().tolist()
                confs = boxes.conf.cpu().tolist()
                clss = boxes.cls.cpu().tolist()
                for (cx, cy, w, h), score, cls in zip(xywh, confs, clss, strict=False):
                    d = Detection2D()
                    d.header = msg.header
                    d.bbox = BoundingBox2D()
                    d.bbox.center.position.x = float(cx)
                    d.bbox.center.position.y = float(cy)
                    d.bbox.size_x = float(w)
                    d.bbox.size_y = float(h)
                    hyp = ObjectHypothesisWithPose()
                    hyp.hypothesis.class_id = str(int(cls))
                    hyp.hypothesis.score = float(score)
                    d.results.append(hyp)
                    out.detections.append(d)

        self.det_pub.publish(out)
        self.latency_pub.publish(Float32(data=float(latency_ms)))


def detections_from_ultralytics(result: Any) -> list[DetectionRecord]:
    """Pure function for unit tests: convert an Ultralytics result-like object.

    Accepts anything with ``.boxes.{xywh, conf, cls}`` tensors or lists.
    """
    records: list[DetectionRecord] = []
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return records
    xywh = getattr(boxes.xywh, "tolist", lambda: boxes.xywh)()
    confs = getattr(boxes.conf, "tolist", lambda: boxes.conf)()
    clss = getattr(boxes.cls, "tolist", lambda: boxes.cls)()
    for (cx, cy, w, h), score, cls in zip(xywh, confs, clss, strict=False):
        records.append(
            DetectionRecord(
                class_id=int(cls),
                score=float(score),
                cx=float(cx),
                cy=float(cy),
                w=float(w),
                h=float(h),
            )
        )
    return records


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - ROS entry
    if not _ROS_AVAILABLE:
        print("[WHIPPET ros2] rclpy not available on this host; exiting.")
        return 1
    rclpy.init(args=argv)
    node = WhippetDetectionNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0


__all__ = [
    "DetectionRecord",
    "WhippetDetectionNode",
    "detections_from_ultralytics",
    "main",
]
