"""YOLOv8 vehicle detection with Ultralytics' built-in ByteTrack integration."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class TrackedVehicle:
    track_id: int | None
    class_name: str
    confidence: float
    bounding_box: tuple[int, int, int, int]
    centre_point: tuple[float, float]
    bottom_centre_point: tuple[float, float]
    detection_source: str = "yolo"


class VehicleDetector:
    VEHICLE_CLASSES = [2, 3, 5, 7]

    def __init__(self, model_name: str = "yolov8n.pt", confidence: float = 0.25):
        from ultralytics import YOLO

        self.model = YOLO(model_name)
        self.confidence = float(confidence)

    def track(self, frame: np.ndarray) -> list[TrackedVehicle]:
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=self.VEHICLE_CLASSES,
            conf=self.confidence,
            verbose=False,
        )
        vehicles: list[TrackedVehicle] = []
        if not results or results[0].boxes is None:
            return vehicles
        boxes = results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        track_ids = (
            boxes.id.cpu().numpy().astype(int)
            if boxes.id is not None
            else [None] * len(xyxy)
        )
        names = results[0].names
        for box, confidence, class_id, track_id in zip(
            xyxy, confidences, classes, track_ids
        ):
            x1, y1, x2, y2 = (int(value) for value in box)
            vehicles.append(
                TrackedVehicle(
                    None if track_id is None else int(track_id),
                    str(names[class_id]),
                    float(confidence),
                    (x1, y1, x2, y2),
                    ((x1 + x2) / 2.0, (y1 + y2) / 2.0),
                    ((x1 + x2) / 2.0, float(y2)),
                )
            )
        return vehicles

    @staticmethod
    def draw(frame: np.ndarray, vehicles: list[TrackedVehicle]) -> None:
        for vehicle in vehicles:
            # Appearance observations already use the parking polygon itself;
            # another box and label over every occupied bay would be cluttered.
            if vehicle.detection_source in ("appearance", "slot_classifier"):
                continue
            x1, y1, x2, y2 = vehicle.bounding_box
            confirmed = vehicle.track_id is not None
            color = (255, 170, 30) if confirmed else (140, 140, 140)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            identity = f"ID {vehicle.track_id}" if confirmed else "unconfirmed"
            label = (
                f"{vehicle.class_name.title()} {identity} - {vehicle.confidence:.2f}"
            )
            cv2.putText(
                frame,
                label,
                (x1, max(20, y1 - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
                cv2.LINE_AA,
            )
