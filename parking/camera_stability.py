"""Detect movement of a camera that is expected to remain fixed."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraStability:
    stable: bool
    shift_pixels: float
    rotation_degrees: float
    matches: int
    reason: str

    def as_dict(self) -> dict:
        return {
            "stable": self.stable,
            "shift_pixels": round(self.shift_pixels, 2),
            "rotation_degrees": round(self.rotation_degrees, 2),
            "matches": self.matches,
            "reason": self.reason,
        }


class CameraStabilityMonitor:
    def __init__(self, config: dict | None = None):
        settings = config or {}
        self.enabled = bool(settings.get("enabled", True))
        self.check_interval = max(1, int(settings.get("check_interval_frames", 12)))
        self.maximum_shift = float(settings.get("maximum_shift_pixels", 8))
        self.maximum_rotation = float(settings.get("maximum_rotation_degrees", 1.5))
        self.minimum_matches = int(settings.get("minimum_matches", 25))
        self.confirmation_checks = max(1, int(settings.get("confirmation_checks", 2)))
        self.analysis_width = int(settings.get("analysis_width", 480))
        self.orb = cv2.ORB_create(nfeatures=1000)
        self.reference_keypoints = None
        self.reference_descriptors = None
        self.reference_scale = 1.0
        self.frame_count = 0
        self.bad_checks = 0
        self.last_result = CameraStability(True, 0.0, 0.0, 0, "Initializing")

    def _features(self, frame: np.ndarray):
        height, width = frame.shape[:2]
        scale = min(1.0, self.analysis_width / width)
        small = cv2.resize(
            frame,
            (int(width * scale), int(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = self.orb.detectAndCompute(gray, None)
        return keypoints, descriptors, scale

    def assess(self, frame: np.ndarray) -> CameraStability:
        if not self.enabled:
            return CameraStability(True, 0.0, 0.0, 0, "Disabled")
        self.frame_count += 1
        if self.reference_descriptors is None:
            (
                self.reference_keypoints,
                self.reference_descriptors,
                self.reference_scale,
            ) = self._features(frame)
            self.last_result = CameraStability(True, 0.0, 0.0, 0, "Reference captured")
            return self.last_result
        if self.frame_count % self.check_interval:
            return self.last_result

        keypoints, descriptors, scale = self._features(frame)
        if descriptors is None or len(keypoints) < self.minimum_matches:
            self.last_result = CameraStability(
                self.last_result.stable,
                self.last_result.shift_pixels,
                self.last_result.rotation_degrees,
                0,
                "Insufficient stable scene features",
            )
            return self.last_result

        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        pairs = matcher.knnMatch(self.reference_descriptors, descriptors, k=2)
        good = [
            first for first, second in pairs if first.distance < 0.75 * second.distance
        ]
        if len(good) < self.minimum_matches:
            self.last_result = CameraStability(
                self.last_result.stable,
                self.last_result.shift_pixels,
                self.last_result.rotation_degrees,
                len(good),
                "Insufficient matched reference features",
            )
            return self.last_result

        reference_points = np.float32(
            [self.reference_keypoints[item.queryIdx].pt for item in good]
        )
        current_points = np.float32([keypoints[item.trainIdx].pt for item in good])
        transform, inliers = cv2.estimateAffinePartial2D(
            reference_points,
            current_points,
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0,
        )
        if transform is None:
            return self.last_result
        shift = math.hypot(transform[0, 2], transform[1, 2]) / max(scale, 0.001)
        rotation = abs(math.degrees(math.atan2(transform[1, 0], transform[0, 0])))
        moved = shift > self.maximum_shift or rotation > self.maximum_rotation
        self.bad_checks = self.bad_checks + 1 if moved else 0
        stable = self.bad_checks < self.confirmation_checks
        reason = (
            "Camera moved; parking coordinates are not trustworthy"
            if not stable
            else ("Possible camera movement" if moved else "Camera stable")
        )
        matched_inliers = int(inliers.sum()) if inliers is not None else len(good)
        self.last_result = CameraStability(
            stable, shift, rotation, matched_inliers, reason
        )
        return self.last_result
