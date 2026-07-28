import cv2
import numpy as np

from parking.overhead_fallback import OverheadAppearanceDetector
from parking.parking_spaces import ParkingSpace


def test_overhead_fallback_distinguishes_textured_vehicle_from_empty_bay():
    frame = np.full((100, 210, 3), 110, dtype=np.uint8)
    empty = ParkingSpace("A01", ((5, 5), (100, 5), (100, 95), (5, 95)))
    occupied = ParkingSpace("A02", ((110, 5), (205, 5), (205, 95), (110, 95)))
    cv2.rectangle(frame, (125, 20), (190, 80), (225, 225, 225), -1)
    cv2.rectangle(frame, (140, 30), (175, 70), (30, 30, 30), 3)
    detector = OverheadAppearanceDetector(
        [empty, occupied],
        {"minimum_intensity_std": 20, "minimum_edge_ratio": 0.01},
    )
    vehicles = detector.detect(frame)
    assert [vehicle.track_id for vehicle in vehicles] == [100_002]
    assert vehicles[0].detection_source == "appearance"
