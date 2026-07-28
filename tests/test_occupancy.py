from parking.detector import TrackedVehicle
from parking.occupancy import OccupancyManager, SpaceState
from parking.parking_spaces import ParkingSpace


SPACE = ParkingSpace("A01", ((0, 0), (100, 0), (100, 100), (0, 100)))


def vehicle(track_id=7, centre=(50.0, 50.0)):
    return TrackedVehicle(
        track_id=track_id,
        class_name="car",
        confidence=0.9,
        bounding_box=(30, 20, 70, 70),
        centre_point=centre,
        bottom_centre_point=(centre[0], min(99.0, centre[1] + 20)),
    )


def manager(**overrides):
    config = {
        "occupied_confirmation_frames": 3,
        "vacant_confirmation_frames": 3,
        "occlusion_grace_frames": 3,
        "minimum_dwell_seconds": 1.0,
        "maximum_stationary_movement": 3.0,
    }
    config.update(overrides)
    return OccupancyManager([SPACE], config)


def occupy(subject):
    transitions = []
    transitions += subject.update([vehicle()], 0.0)
    transitions += subject.update([vehicle()], 0.5)
    transitions += subject.update([vehicle()], 1.0)
    return transitions


def test_one_frame_does_not_immediately_mark_occupied():
    subject = manager()
    assert subject.update([vehicle()], 0.0) == []
    assert subject.runtime["A01"].state == SpaceState.OCCUPIED_CANDIDATE


def test_repeated_stationary_matching_marks_occupied():
    transitions = occupy(manager())
    assert [item.event_type for item in transitions] == ["SLOT_OCCUPIED"]


def test_fast_passing_vehicle_does_not_mark_occupied():
    subject = manager(minimum_dwell_seconds=0.5)
    subject.update([vehicle(centre=(10.0, 50.0))], 0.0)
    subject.update([vehicle(centre=(45.0, 50.0))], 0.3)
    transitions = subject.update([vehicle(centre=(80.0, 50.0))], 0.6)
    assert transitions == []
    assert subject.runtime["A01"].state == SpaceState.OCCUPIED_CANDIDATE


def test_short_missed_detection_preserves_occupancy():
    subject = manager()
    occupy(subject)
    assert subject.update([], 1.5) == []
    assert subject.runtime["A01"].state == SpaceState.VACANT_CANDIDATE
    subject.update([vehicle()], 2.0)
    assert subject.runtime["A01"].state == SpaceState.OCCUPIED


def test_prolonged_absence_marks_vacant():
    subject = manager()
    occupy(subject)
    assert subject.update([], 1.5) == []
    assert subject.update([], 2.0) == []
    transitions = subject.update([], 2.5)
    assert transitions[0].event_type == "SLOT_VACATED"
    assert subject.runtime["A01"].state == SpaceState.VACANT


def test_unusable_visibility_becomes_unknown_without_vacating():
    subject = manager(
        unknown_after_seconds=1.0,
        recovery_confirmation_frames=2,
    )
    occupy(subject)
    assert subject.runtime["A01"].state == SpaceState.OCCUPIED
    assert subject.update([], 1.5, quality_usable=False) == []
    assert subject.runtime["A01"].state == SpaceState.OCCUPIED
    assert subject.update([], 2.6, quality_usable=False) == []
    assert subject.runtime["A01"].state == SpaceState.UNKNOWN
    assert subject.detailed_counts() == (0, 0, 1)

    subject.update([vehicle()], 3.0, quality_usable=True)
    assert subject.runtime["A01"].state == SpaceState.UNKNOWN
    subject.update([vehicle()], 3.1, quality_usable=True)
    assert subject.runtime["A01"].state == SpaceState.OCCUPIED


def test_degraded_weather_requires_longer_confirmation():
    subject = manager(
        minimum_dwell_seconds=0,
        bad_weather_confirmation_multiplier=2,
    )
    for frame_number in range(5):
        transitions = subject.update(
            [vehicle()], frame_number * 0.1, degraded_weather=True
        )
        assert transitions == []
    transitions = subject.update([vehicle()], 0.5, degraded_weather=True)
    assert transitions[0].event_type == "SLOT_OCCUPIED"
