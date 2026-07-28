"""Shared parking-space crop helper for datasets and inference."""

from __future__ import annotations

import cv2
import numpy as np

from .parking_spaces import ParkingSpace


def crop_parking_space(
    frame: np.ndarray,
    space: ParkingSpace,
    output_size: tuple[int, int] = (224, 224),
) -> np.ndarray:
    x, y, width, height = cv2.boundingRect(space.contour)
    x = max(0, x)
    y = max(0, y)
    width = min(width, frame.shape[1] - x)
    height = min(height, frame.shape[0] - y)
    crop = frame[y : y + height, x : x + width].copy()
    local_contour = space.contour.copy()
    local_contour[:, 0, 0] -= x
    local_contour[:, 0, 1] -= y
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [local_contour], 255)
    crop[mask == 0] = 0
    return cv2.resize(crop, output_size, interpolation=cv2.INTER_AREA)
