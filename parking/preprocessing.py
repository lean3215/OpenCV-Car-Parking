"""Small, defensive enhancements for difficult lighting and moderate weather."""

from __future__ import annotations

import logging

import cv2
import numpy as np

from .weather import FrameQuality, WeatherCondition

LOGGER = logging.getLogger(__name__)


class FramePreprocessor:
    def __init__(self, config: dict | None = None):
        self.config = config or {}
        self.enabled = bool(self.config.get("enabled", True))
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    @staticmethod
    def brightness(frame: np.ndarray) -> float:
        return float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())

    @staticmethod
    def contrast(frame: np.ndarray) -> float:
        return float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).std())

    @staticmethod
    def _gamma(frame: np.ndarray, gamma: float) -> np.ndarray:
        table = np.array(
            [((value / 255.0) ** gamma) * 255 for value in range(256)],
            dtype=np.uint8,
        )
        return cv2.LUT(frame, table)

    def _apply_clahe(self, frame: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        light, channel_a, channel_b = cv2.split(lab)
        light = self.clahe.apply(light)
        return cv2.cvtColor(cv2.merge((light, channel_a, channel_b)), cv2.COLOR_LAB2BGR)

    @staticmethod
    def _stretch(frame: np.ndarray) -> np.ndarray:
        minimum, maximum = np.percentile(frame, (2, 98))
        if maximum - minimum <= 10:
            return frame
        return np.clip(
            (frame.astype(np.float32) - minimum) * (255.0 / (maximum - minimum)),
            0,
            255,
        ).astype(np.uint8)

    def process(
        self, frame: np.ndarray, quality: FrameQuality | None = None
    ) -> np.ndarray:
        if not self.enabled:
            return frame
        try:
            result = frame.copy()
            condition = (
                quality.condition
                if quality is not None
                else (
                    WeatherCondition.DARK
                    if self.brightness(result) < 75
                    else WeatherCondition.NORMAL
                )
            )
            if self.config.get("gamma_correction", True):
                if condition == WeatherCondition.DARK:
                    result = self._gamma(result, 0.55)
                elif condition == WeatherCondition.OVEREXPOSED:
                    result = self._gamma(result, 1.35)

            if self.config.get("clahe", True) and condition in (
                WeatherCondition.DARK,
                WeatherCondition.LOW_CONTRAST,
            ):
                result = self._apply_clahe(result)

            if condition == WeatherCondition.LOW_CONTRAST:
                result = self._stretch(result)

            if self.config.get("denoise", True) and condition in (
                WeatherCondition.DARK,
                WeatherCondition.NOISY,
            ):
                result = cv2.GaussianBlur(result, (3, 3), 0)
            return result
        except Exception:
            LOGGER.exception("Frame preprocessing failed; using the original frame")
            return frame
