import cv2
import numpy as np

from parking.camera_stability import CameraStabilityMonitor


def textured_frame():
    rng = np.random.default_rng(8)
    frame = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
    for x in range(20, 300, 40):
        cv2.circle(frame, (x, 120), 8, (255, 255, 255), 2)
    return frame


def test_camera_shift_is_detected():
    frame = textured_frame()
    monitor = CameraStabilityMonitor(
        {
            "check_interval_frames": 1,
            "maximum_shift_pixels": 8,
            "confirmation_checks": 1,
            "minimum_matches": 15,
            "analysis_width": 320,
        }
    )
    assert monitor.assess(frame).stable
    transform = np.float32([[1, 0, 20], [0, 1, 0]])
    shifted = cv2.warpAffine(frame, transform, (320, 240))
    result = monitor.assess(shifted)
    assert not result.stable
    assert result.shift_pixels > 15
