"""Tracked-vehicle parking-space association and temporal state confirmation."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum

import cv2

from .detector import TrackedVehicle
from .parking_spaces import ParkingSpace


class SpaceState(str, Enum):
    VACANT = "VACANT"
    OCCUPIED = "OCCUPIED"
    OCCUPIED_CANDIDATE = "OCCUPIED_CANDIDATE"
    VACANT_CANDIDATE = "VACANT_CANDIDATE"
    UNKNOWN = "UNKNOWN"


@dataclass
class SpaceRuntime:
    state: SpaceState = SpaceState.VACANT
    track_id: int | None = None
    vehicle_class: str = ""
    candidate_track_id: int | None = None
    candidate_frames: int = 0
    candidate_since: float | None = None
    missed_frames: int = 0
    occupied_since: float | None = None
    state_before_unknown: SpaceState | None = None
    centres: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=8))


@dataclass(frozen=True)
class OccupancyTransition:
    event_type: str
    slot_id: str
    track_id: int | None
    vehicle_class: str
    timestamp: float
    duration_seconds: float | None = None


class OccupancyManager:
    COLORS = {
        SpaceState.VACANT: (45, 190, 65),
        SpaceState.OCCUPIED: (35, 35, 220),
        SpaceState.OCCUPIED_CANDIDATE: (0, 210, 255),
        SpaceState.VACANT_CANDIDATE: (0, 210, 255),
        SpaceState.UNKNOWN: (145, 145, 145),
    }

    def __init__(self, spaces: list[ParkingSpace], config: dict | None = None):
        settings = config or {}
        self.spaces = spaces
        self.occupied_frames = int(settings.get("occupied_confirmation_frames", 8))
        self.vacant_frames = int(settings.get("vacant_confirmation_frames", 12))
        self.grace_frames = int(settings.get("occlusion_grace_frames", 15))
        self.minimum_dwell = float(settings.get("minimum_dwell_seconds", 1.5))
        self.maximum_movement = float(settings.get("maximum_stationary_movement", 4.0))
        self.bad_weather_multiplier = float(
            settings.get("bad_weather_confirmation_multiplier", 1.75)
        )
        self.unknown_after = float(settings.get("unknown_after_seconds", 3.0))
        self.recovery_frames = int(settings.get("recovery_confirmation_frames", 15))
        self.unusable_since: float | None = None
        self.recovery_count = 0
        self.runtime = {space.id: SpaceRuntime() for space in spaces}

    @staticmethod
    def _movement(points: deque[tuple[float, float]]) -> float:
        if len(points) < 3:
            return math.inf
        pairs = zip(list(points)[:-1], list(points)[1:])
        distances = [math.dist(first, second) for first, second in pairs]
        return sum(distances) / len(distances)

    def _match(
        self, space: ParkingSpace, vehicles: list[TrackedVehicle]
    ) -> TrackedVehicle | None:
        candidates: list[tuple[float, TrackedVehicle]] = []
        for vehicle in vehicles:
            if vehicle.track_id is None:
                continue
            bottom_inside = space.contains(vehicle.bottom_centre_point)
            centre_inside = space.contains(vehicle.centre_point)
            if bottom_inside or centre_inside:
                score = (2.0 if bottom_inside else 1.0) + vehicle.confidence
                candidates.append((score, vehicle))
        if not candidates:
            return None
        return max(candidates, key=lambda item: item[0])[1]

    def update(
        self,
        vehicles: list[TrackedVehicle],
        timestamp: float,
        *,
        quality_usable: bool = True,
        degraded_weather: bool = False,
    ) -> list[OccupancyTransition]:
        if not quality_usable:
            if self.unusable_since is None:
                self.unusable_since = timestamp
                self._freeze_confirmed_states()
            self.recovery_count = 0
            if timestamp - self.unusable_since >= self.unknown_after:
                self._set_unknown()
            return []

        if self.unusable_since is not None:
            if any(
                status.state == SpaceState.UNKNOWN for status in self.runtime.values()
            ):
                self.recovery_count += 1
                if self.recovery_count < self.recovery_frames:
                    return []
                self._restore_from_unknown()
            self.unusable_since = None
            self.recovery_count = 0

        multiplier = self.bad_weather_multiplier if degraded_weather else 1.0
        occupied_required = max(1, math.ceil(self.occupied_frames * multiplier))
        vacant_required = max(1, math.ceil(self.vacant_frames * multiplier))
        grace_required = max(1, math.ceil(self.grace_frames * multiplier))
        minimum_dwell = self.minimum_dwell * multiplier
        direct_matches: dict[str, TrackedVehicle] = {}
        general_vehicles: list[TrackedVehicle] = []
        for vehicle in vehicles:
            if vehicle.detection_source == "appearance" and vehicle.track_id:
                index = vehicle.track_id - 100_001
            elif vehicle.detection_source == "slot_classifier" and vehicle.track_id:
                index = vehicle.track_id - 200_001
            else:
                general_vehicles.append(vehicle)
                continue
            if 0 <= index < len(self.spaces):
                direct_matches[self.spaces[index].id] = vehicle
        transitions: list[OccupancyTransition] = []
        for space in self.spaces:
            status = self.runtime[space.id]
            match = direct_matches.get(space.id)
            if match is None and general_vehicles:
                match = self._match(space, general_vehicles)

            if status.state in (
                SpaceState.VACANT,
                SpaceState.OCCUPIED_CANDIDATE,
            ):
                if match is None:
                    self._reset_to_vacant(status)
                    continue
                if status.candidate_track_id != match.track_id:
                    status.candidate_track_id = match.track_id
                    status.candidate_frames = 1
                    status.candidate_since = timestamp
                    status.centres.clear()
                else:
                    status.candidate_frames += 1
                status.centres.append(match.centre_point)
                status.vehicle_class = match.class_name
                status.state = SpaceState.OCCUPIED_CANDIDATE
                dwell = (
                    timestamp - status.candidate_since
                    if status.candidate_since is not None
                    else 0.0
                )
                slow = self._movement(status.centres) <= self.maximum_movement
                if (
                    status.candidate_frames >= occupied_required
                    and dwell >= minimum_dwell
                    and slow
                ):
                    status.state = SpaceState.OCCUPIED
                    status.track_id = match.track_id
                    status.occupied_since = timestamp
                    status.missed_frames = 0
                    transitions.append(
                        OccupancyTransition(
                            "SLOT_OCCUPIED",
                            space.id,
                            match.track_id,
                            match.class_name,
                            timestamp,
                        )
                    )
                continue

            same_vehicle = match is not None and match.track_id == status.track_id
            if same_vehicle:
                status.state = SpaceState.OCCUPIED
                status.missed_frames = 0
                status.centres.append(match.centre_point)
                continue

            status.missed_frames += 1
            status.state = SpaceState.VACANT_CANDIDATE
            required_absence = max(grace_required, vacant_required)
            if status.missed_frames >= required_absence:
                duration = (
                    timestamp - status.occupied_since
                    if status.occupied_since is not None
                    else None
                )
                transitions.append(
                    OccupancyTransition(
                        "SLOT_VACATED",
                        space.id,
                        status.track_id,
                        status.vehicle_class,
                        timestamp,
                        duration,
                    )
                )
                self._reset_to_vacant(status)
        return transitions

    def _freeze_confirmed_states(self) -> None:
        for status in self.runtime.values():
            if status.state == SpaceState.OCCUPIED_CANDIDATE:
                self._reset_to_vacant(status)
            elif status.state == SpaceState.VACANT_CANDIDATE:
                status.state = SpaceState.OCCUPIED
                status.missed_frames = 0
            status.candidate_track_id = None
            status.candidate_frames = 0
            status.candidate_since = None
            status.centres.clear()

    def _set_unknown(self) -> None:
        for status in self.runtime.values():
            if status.state == SpaceState.UNKNOWN:
                continue
            status.state_before_unknown = (
                SpaceState.OCCUPIED
                if status.state == SpaceState.OCCUPIED
                else SpaceState.VACANT
            )
            status.state = SpaceState.UNKNOWN

    def _restore_from_unknown(self) -> None:
        for status in self.runtime.values():
            if status.state != SpaceState.UNKNOWN:
                continue
            previous = status.state_before_unknown or SpaceState.VACANT
            status.state = previous
            status.state_before_unknown = None
            if previous == SpaceState.VACANT:
                self._reset_to_vacant(status)

    @staticmethod
    def _reset_to_vacant(status: SpaceRuntime) -> None:
        status.state = SpaceState.VACANT
        status.track_id = None
        status.vehicle_class = ""
        status.candidate_track_id = None
        status.candidate_frames = 0
        status.candidate_since = None
        status.missed_frames = 0
        status.occupied_since = None
        status.state_before_unknown = None
        status.centres.clear()

    def counts(self) -> tuple[int, int]:
        occupied, vacant, _unknown = self.detailed_counts()
        return occupied, vacant

    def detailed_counts(self) -> tuple[int, int, int]:
        occupied = sum(
            item.state in (SpaceState.OCCUPIED, SpaceState.VACANT_CANDIDATE)
            for item in self.runtime.values()
        )
        unknown = sum(
            item.state == SpaceState.UNKNOWN for item in self.runtime.values()
        )
        vacant = len(self.spaces) - occupied - unknown
        return occupied, vacant, unknown

    def draw(self, frame, timestamp: float) -> None:
        for space in self.spaces:
            status = self.runtime[space.id]
            if status.state == SpaceState.OCCUPIED:
                color = self.COLORS[SpaceState.OCCUPIED]
            elif status.state == SpaceState.VACANT_CANDIDATE:
                color = self.COLORS[SpaceState.VACANT_CANDIDATE]
            elif status.state == SpaceState.UNKNOWN:
                color = self.COLORS[SpaceState.UNKNOWN]
            else:
                color = self.COLORS[SpaceState.VACANT]
            cv2.polylines(frame, [space.contour], True, color, 2)
            x, y = space.points[0]
            cv2.putText(
                frame,
                space.id,
                (x, max(18, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
                cv2.LINE_AA,
            )

    def status_rows(self, timestamp: float) -> list[dict]:
        rows = []
        for space in self.spaces:
            status = self.runtime[space.id]
            rows.append(
                {
                    "slot_id": space.id,
                    "state": status.state.value,
                    "track_id": status.track_id,
                    "vehicle_class": status.vehicle_class,
                    "duration_seconds": (
                        round(max(0, timestamp - status.occupied_since), 1)
                        if status.occupied_since is not None
                        else 0
                    ),
                }
            )
        return rows
