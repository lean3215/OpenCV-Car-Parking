"""Parking-space configuration, geometry, scaling, and drawing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


@dataclass(frozen=True)
class ParkingSpace:
    id: str
    points: tuple[tuple[int, int], ...]

    @property
    def contour(self) -> np.ndarray:
        return np.asarray(self.points, dtype=np.int32).reshape((-1, 1, 2))

    def contains(self, point: tuple[float, float]) -> bool:
        return (
            cv2.pointPolygonTest(
                self.contour.astype(np.float32),
                (float(point[0]), float(point[1])),
                False,
            )
            >= 0
        )

    def scaled(self, scale_x: float, scale_y: float) -> "ParkingSpace":
        points = tuple(
            (int(round(x * scale_x)), int(round(y * scale_y))) for x, y in self.points
        )
        return ParkingSpace(self.id, points)


def load_parking_spaces(
    filename: str | Path, target_size: tuple[int, int] | None = None
) -> list[ParkingSpace]:
    path = Path(filename)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    spaces = [
        ParkingSpace(
            str(item["id"]),
            tuple((int(point[0]), int(point[1])) for point in item["points"]),
        )
        for item in payload.get("spaces", [])
        if len(item.get("points", [])) >= 3
    ]
    if target_size:
        source_width = int(payload.get("frame_width", target_size[0]))
        source_height = int(payload.get("frame_height", target_size[1]))
        if source_width > 0 and source_height > 0:
            sx = target_size[0] / source_width
            sy = target_size[1] / source_height
            spaces = [space.scaled(sx, sy) for space in spaces]
    return spaces


def save_parking_spaces(
    filename: str | Path,
    spaces: Iterable[ParkingSpace],
    frame_size: tuple[int, int],
) -> None:
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "frame_width": int(frame_size[0]),
        "frame_height": int(frame_size[1]),
        "spaces": [
            {"id": space.id, "points": [list(point) for point in space.points]}
            for space in spaces
        ],
    }
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
