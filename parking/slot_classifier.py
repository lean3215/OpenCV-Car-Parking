"""Optional MobileNetV3 slot-occupancy inference."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .detector import TrackedVehicle
from .parking_spaces import ParkingSpace
from .slot_crops import crop_parking_space


class SlotOccupancyClassifier:
    def __init__(
        self,
        spaces: list[ParkingSpace],
        model_path: str | Path,
        occupied_threshold: float = 0.75,
        input_size: int | None = None,
    ):
        import torch
        from torch import nn
        from torchvision import models

        self.torch = torch
        self.spaces = spaces
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(
            Path(model_path), map_location=self.device, weights_only=True
        )
        self.class_names = checkpoint["class_names"]
        self.input_size = int(input_size or checkpoint.get("input_size", 224))
        self.occupied_threshold = float(occupied_threshold)
        self.model = models.mobilenet_v3_small(weights=None)
        self.model.classifier[-1] = nn.Linear(
            self.model.classifier[-1].in_features, len(self.class_names)
        )
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(self.device).eval()
        self.mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)

    def _tensor(self, frame: np.ndarray):
        crops = []
        for space in self.spaces:
            crop = crop_parking_space(frame, space, (self.input_size, self.input_size))
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            normalized = (rgb - self.mean) / self.std
            crops.append(np.transpose(normalized, (2, 0, 1)))
        return self.torch.from_numpy(np.stack(crops)).to(self.device)

    def detect(self, frame: np.ndarray) -> tuple[list[TrackedVehicle], list[dict]]:
        with self.torch.no_grad():
            probabilities = self.torch.softmax(self.model(self._tensor(frame)), dim=1)
        values = probabilities.cpu().numpy()
        occupied_index = self.class_names.index("occupied")
        vehicles = []
        predictions = []
        for index, (space, scores) in enumerate(zip(self.spaces, values)):
            best_index = int(scores.argmax())
            label = self.class_names[best_index]
            confidence = float(scores[best_index])
            occupied_probability = float(scores[occupied_index])
            predictions.append(
                {
                    "slot_id": space.id,
                    "label": label,
                    "confidence": round(confidence, 4),
                    "occupied_probability": round(occupied_probability, 4),
                }
            )
            if occupied_probability < self.occupied_threshold:
                continue
            x, y, width, height = cv2.boundingRect(space.contour)
            moments = cv2.moments(space.contour)
            centre = (
                moments["m10"] / moments["m00"],
                moments["m01"] / moments["m00"],
            )
            vehicles.append(
                TrackedVehicle(
                    200_001 + index,
                    "car",
                    occupied_probability,
                    (x, y, x + width - 1, y + height - 1),
                    centre,
                    centre,
                    "slot_classifier",
                )
            )
        return vehicles, predictions
