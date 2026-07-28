import numpy as np

from parking.preprocessing import FramePreprocessor
from parking.weather import FrameQualityMonitor, WeatherCondition


def test_black_frame_is_unusable():
    monitor = FrameQualityMonitor()
    quality = monitor.assess(np.zeros((100, 100, 3), dtype=np.uint8))
    assert quality.condition == WeatherCondition.UNUSABLE
    assert not quality.usable


def test_low_contrast_frame_is_detected():
    frame = np.full((100, 100, 3), 100, dtype=np.uint8)
    frame[:, :50] = 108
    monitor = FrameQualityMonitor({"minimum_focus": 0, "unusable_contrast": 2})
    quality = monitor.assess(frame)
    assert quality.condition == WeatherCondition.LOW_CONTRAST
    assert quality.usable


def test_dark_preprocessing_increases_brightness():
    rng = np.random.default_rng(4)
    frame = rng.integers(15, 45, (100, 100, 3), dtype=np.uint8)
    monitor = FrameQualityMonitor({"minimum_focus": 0})
    quality = monitor.assess(frame)
    assert quality.condition == WeatherCondition.DARK
    processed = FramePreprocessor().process(frame, quality)
    assert processed.mean() > frame.mean()
