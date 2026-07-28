"""Frame-quality assessment for adaptive weather and lighting behavior."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum

import cv2
import numpy as np


class WeatherCondition(str, Enum):
    NORMAL = "NORMAL"
    DARK = "DARK"
    OVEREXPOSED = "OVEREXPOSED"
    LOW_CONTRAST = "LOW_CONTRAST"
    NOISY = "NOISY"
    UNUSABLE = "UNUSABLE"


@dataclass(frozen=True)
class FrameQuality:
    condition: WeatherCondition
    usable: bool
    brightness: float
    contrast: float
    focus: float
    dark_fraction: float
    bright_fraction: float
    temporal_difference: float
    reason: str

    def as_dict(self) -> dict:
        result = asdict(self)
        result["condition"] = self.condition.value
        return result


class FrameQualityMonitor:
    def __init__(self, config: dict | None = None):
        settings = config or {}
        self.dark_brightness = float(settings.get("dark_brightness", 60))
        self.overexposed_brightness = float(settings.get("overexposed_brightness", 205))
        self.low_contrast = float(settings.get("low_contrast", 28))
        self.unusable_brightness = float(settings.get("unusable_brightness", 12))
        self.unusable_contrast = float(settings.get("unusable_contrast", 5))
        self.minimum_focus = float(settings.get("minimum_focus", 8))
        self.maximum_dark_fraction = float(settings.get("maximum_dark_fraction", 0.92))
        self.maximum_bright_fraction = float(
            settings.get("maximum_bright_fraction", 0.75)
        )
        self.noisy_temporal_difference = float(
            settings.get("noisy_temporal_difference", 22)
        )
        self._previous_small: np.ndarray | None = None

    def assess(self, frame: np.ndarray) -> FrameQuality:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = float(gray.mean())
        contrast = float(gray.std())
        focus = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        dark_fraction = float(np.mean(gray < 20))
        bright_fraction = float(np.mean(gray > 245))
        small = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
        temporal_difference = (
            float(cv2.absdiff(small, self._previous_small).mean())
            if self._previous_small is not None
            else 0.0
        )
        self._previous_small = small

        unusable_reason = ""
        if brightness < self.unusable_brightness:
            unusable_reason = "Scene is too dark"
        elif contrast < self.unusable_contrast:
            unusable_reason = "Scene has almost no visible contrast"
        elif focus < self.minimum_focus:
            unusable_reason = "Scene is severely blurred or obstructed"
        elif dark_fraction > self.maximum_dark_fraction:
            unusable_reason = "Most of the scene is black"
        elif bright_fraction > self.maximum_bright_fraction:
            unusable_reason = "Most of the scene is overexposed"

        if unusable_reason:
            condition = WeatherCondition.UNUSABLE
            usable = False
            reason = unusable_reason
        elif brightness < self.dark_brightness:
            condition = WeatherCondition.DARK
            usable = True
            reason = "Low-light enhancement active"
        elif brightness > self.overexposed_brightness:
            condition = WeatherCondition.OVEREXPOSED
            usable = True
            reason = "Overexposure correction active"
        elif contrast < self.low_contrast:
            condition = WeatherCondition.LOW_CONTRAST
            usable = True
            reason = "Low-contrast or fog enhancement active"
        elif temporal_difference > self.noisy_temporal_difference:
            condition = WeatherCondition.NOISY
            usable = True
            reason = "High temporal noise; stronger confirmation active"
        else:
            condition = WeatherCondition.NORMAL
            usable = True
            reason = "Visibility acceptable"

        return FrameQuality(
            condition,
            usable,
            round(brightness, 2),
            round(contrast, 2),
            round(focus, 2),
            round(dark_fraction, 4),
            round(bright_fraction, 4),
            round(temporal_difference, 2),
            reason,
        )
