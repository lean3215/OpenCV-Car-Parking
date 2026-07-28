"""Simple fallback for near-vertical cameras where COCO YOLO finds no vehicles.

This is intentionally secondary to YOLO/ByteTrack. It measures texture and
edge evidence inside each manually marked bay, then emits stable, slot-scoped
visual observations for the normal temporal occupancy state machine.
"""

from __future__ import annotations

import cv2
import numpy as np

from .detector import TrackedVehicle
from .parking_spaces import ParkingSpace


class OverheadAppearanceDetector:
    def __init__(self, spaces: list[ParkingSpace], config: dict | None = None):
        settings = config or {}
        self.spaces = spaces
        self.enabled = bool(settings.get("enabled", True))
        self.minimum_std = float(settings.get("minimum_intensity_std", 30.0))
        self.minimum_edge_ratio = float(settings.get("minimum_edge_ratio", 0.07))
        self._regions: list[tuple[int, int, int, int, np.ndarray]] = []
        self._prepared_shape: tuple[int, int] | None = None

    def _prepare_regions(self, shape: tuple[int, int]) -> None:
        self._regions.clear()
        for space in self.spaces:
            x, y, width, height = cv2.boundingRect(space.contour)
            local_contour = space.contour.copy()
            local_contour[:, 0, 0] -= x
            local_contour[:, 0, 1] -= y
            mask = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(mask, [local_contour], 255)
            margin = max(3, int(min(width, height) * 0.12))
            kernel_size = margin * 2 + 1
            mask = cv2.erode(mask, np.ones((kernel_size, kernel_size), dtype=np.uint8))
            self._regions.append((x, y, width, height, mask > 0))
        self._prepared_shape = shape

    @staticmethod
    def _polygon_centre(space: ParkingSpace) -> tuple[float, float]:
        moments = cv2.moments(space.contour)
        if moments["m00"] == 0:
            return tuple(map(float, space.points[0]))
        return (
            moments["m10"] / moments["m00"],
            moments["m01"] / moments["m00"],
        )

    def detect(self, frame: np.ndarray) -> list[TrackedVehicle]:
        if not self.enabled:
            return []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self._prepared_shape != gray.shape:
            self._prepare_regions(gray.shape)
        edges = cv2.Canny(gray, 60, 140)
        vehicles: list[TrackedVehicle] = []
        for index, (space, region) in enumerate(zip(self.spaces, self._regions)):
            x, y, width, height, selected = region
            gray_roi = gray[y : y + height, x : x + width]
            edge_roi = edges[y : y + height, x : x + width]
            if not np.any(selected):
                continue
            intensity_std = float(gray_roi[selected].std())
            edge_ratio = float(np.mean(edge_roi[selected] > 0))
            if intensity_std < self.minimum_std or edge_ratio < self.minimum_edge_ratio:
                continue

            edge_y, edge_x = np.where((edge_roi > 0) & selected)
            if len(edge_x):
                centre = (
                    float(x + edge_x.mean()),
                    float(y + edge_y.mean()),
                )
            else:
                centre = self._polygon_centre(space)
            confidence = min(
                0.95,
                0.5
                + 0.2 * (intensity_std / max(self.minimum_std, 1.0) - 1.0)
                + 0.2 * (edge_ratio / max(self.minimum_edge_ratio, 0.001) - 1.0),
            )
            vehicles.append(
                TrackedVehicle(
                    track_id=100_001 + index,
                    class_name="car",
                    confidence=max(0.5, confidence),
                    bounding_box=(x, y, x + width - 1, y + height - 1),
                    centre_point=centre,
                    bottom_centre_point=centre,
                    detection_source="appearance",
                )
            )
        return vehicles
