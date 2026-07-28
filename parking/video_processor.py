"""Single background video-processing loop shared by all Flask clients."""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from .camera_stability import CameraStabilityMonitor
from .detector import VehicleDetector
from .event_logger import EventLogger
from .occupancy import OccupancyManager
from .overhead_fallback import OverheadAppearanceDetector
from .parking_spaces import load_parking_spaces
from .preprocessing import FramePreprocessor
from .slot_classifier import SlotOccupancyClassifier
from .weather import FrameQualityMonitor, WeatherCondition

LOGGER = logging.getLogger(__name__)


class VideoProcessor:
    def __init__(self, config_file: str | Path = "config.json"):
        with Path(config_file).open("r", encoding="utf-8") as file:
            self.config = json.load(file)
        self.width = int(self.config.get("processing_width", 1280))
        self.height = int(self.config.get("processing_height", 720))
        spaces = load_parking_spaces(
            self.config.get("parking_spaces_file", "data/parking_spaces.json"),
            (self.width, self.height),
        )
        self.preprocessor = FramePreprocessor(self.config.get("preprocessing"))
        self.quality_monitor = FrameQualityMonitor(self.config.get("weather_quality"))
        self.camera_monitor = CameraStabilityMonitor(
            self.config.get("camera_stability")
        )
        self.occupancy = OccupancyManager(spaces, self.config.get("occupancy"))
        self.overhead_fallback = OverheadAppearanceDetector(
            spaces, self.config.get("overhead_fallback")
        )
        self.appearance_mode = (
            self.config.get("overhead_fallback", {}).get("mode") == "appearance"
        )
        self.logger = EventLogger()
        interrupted = self.logger.interrupt_active_sessions()
        for session in interrupted:
            self.logger.log_event(
                "SESSION_INTERRUPTED",
                session["slot_id"],
                session["track_id"],
                session["vehicle_class"],
                "Active session interrupted by application restart",
            )
        self.detector: VehicleDetector | None = None
        self.slot_classifier: SlotOccupancyClassifier | None = None
        classifier_config = self.config.get("slot_classifier", {})
        self.classifier_interval = max(
            1, int(classifier_config.get("inference_interval_frames", 1))
        )
        self._classifier_vehicles = []
        self._classifier_predictions = []
        if classifier_config.get("enabled", False):
            model_path = Path(
                classifier_config.get("model_path", "models/slot_mobilenet_v3.pt")
            )
            if model_path.exists():
                try:
                    self.slot_classifier = SlotOccupancyClassifier(
                        spaces,
                        model_path,
                        classifier_config.get("occupied_threshold", 0.75),
                        classifier_config.get("input_size"),
                    )
                except Exception as exc:
                    LOGGER.exception("Unable to load slot classifier")
                    self.logger.log_event(
                        "MODEL_ERROR",
                        description=f"Slot classifier load failed: {exc}",
                    )
            else:
                self.logger.log_event(
                    "MODEL_ERROR",
                    description=f"Slot classifier not found: {model_path}",
                )
        self.latest_frame: bytes | None = None
        self.state = {
            "total": len(spaces),
            "occupied": 0,
            "vacant": len(spaces),
            "unknown": 0,
            "active_tracks": 0,
            "fps": 0.0,
            "weather_condition": "STARTING",
            "quality": {},
            "camera_stability": {},
            "running": False,
            "message": "Starting video processor",
            "spaces": [],
        }
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, name="parking-video-processor", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)

    @staticmethod
    def _capture_source(value):
        if isinstance(value, int):
            return value
        text = str(value)
        return int(text) if text.isdigit() else text

    def _publish_error_frame(self, message: str) -> None:
        image = np.full((self.height, self.width, 3), (25, 28, 34), dtype=np.uint8)
        cv2.putText(
            image,
            message,
            (40, self.height // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (80, 170, 255),
            2,
            cv2.LINE_AA,
        )
        self._publish(image, message=message, running=False)

    def _run(self) -> None:
        source = self._capture_source(
            self.config.get("video_source", "data/videos/carPark.mp4")
        )
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            message = f"Unable to open video source: {source}"
            LOGGER.error(message)
            self.logger.log_event("SOURCE_ERROR", description=message)
            self._publish_error_frame(message)
            return

        source_fps = capture.get(cv2.CAP_PROP_FPS)
        source_fps = source_fps if source_fps and source_fps > 1 else 25.0
        frame_interval = 1.0 / source_fps
        frame_number = 0
        timeline_start = datetime.now().astimezone()
        last_tick = time.perf_counter()
        smoothed_fps = 0.0
        if not self.appearance_mode and self.slot_classifier is None:
            try:
                self.detector = VehicleDetector(
                    self.config.get("model", "yolov8n.pt"),
                    self.config.get("confidence", 0.25),
                )
            except Exception as exc:
                message = f"Unable to load YOLO model: {exc}"
                LOGGER.exception(message)
                self.logger.log_event("MODEL_ERROR", description=message)
                self._publish_error_frame(message)
                capture.release()
                return

        while not self._stop.is_set():
            cycle_start = time.perf_counter()
            ok, frame = capture.read()
            if not ok:
                if self.config.get("loop_video", True):
                    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break
            frame_number += 1
            video_time = frame_number / source_fps
            event_time = timeline_start + timedelta(seconds=video_time)
            frame = cv2.resize(frame, (self.width, self.height))
            quality = self.quality_monitor.assess(frame)
            camera_stability = self.camera_monitor.assess(frame)
            processed = self.preprocessor.process(frame, quality)
            using_fallback = self.appearance_mode
            classifier_predictions = []
            if not quality.usable:
                vehicles = []
            elif self.slot_classifier is not None:
                if (frame_number - 1) % self.classifier_interval == 0:
                    (
                        self._classifier_vehicles,
                        self._classifier_predictions,
                    ) = self.slot_classifier.detect(processed)
                vehicles = self._classifier_vehicles
                classifier_predictions = self._classifier_predictions
                using_fallback = False
            elif self.appearance_mode:
                vehicles = self.overhead_fallback.detect(processed)
            else:
                try:
                    vehicles = self.detector.track(processed)
                except Exception as exc:
                    LOGGER.exception("Vehicle detection failed")
                    self.logger.log_event("MODEL_ERROR", description=str(exc))
                    vehicles = []
                if not vehicles and self.overhead_fallback.enabled:
                    vehicles = self.overhead_fallback.detect(processed)
                    using_fallback = bool(vehicles)

            transitions = self.occupancy.update(
                vehicles,
                video_time,
                quality_usable=quality.usable and camera_stability.stable,
                degraded_weather=quality.condition != WeatherCondition.NORMAL,
            )
            for transition in transitions:
                description = f"{transition.slot_id} changed state"
                if transition.duration_seconds is not None:
                    description += f" after {int(transition.duration_seconds)} seconds"
                self.logger.log_event(
                    transition.event_type,
                    transition.slot_id,
                    transition.track_id,
                    transition.vehicle_class,
                    description,
                    event_time,
                )
                if transition.event_type == "SLOT_OCCUPIED":
                    self.logger.start_session(
                        transition.slot_id,
                        transition.track_id or "",
                        transition.vehicle_class,
                        event_time,
                    )
                else:
                    self.logger.complete_session(transition.slot_id, event_time)

            annotated = frame.copy()
            VehicleDetector.draw(annotated, vehicles)
            self.occupancy.draw(annotated, video_time)
            occupied, vacant, unknown = self.occupancy.detailed_counts()
            active_tracks = len(
                {
                    vehicle.track_id
                    for vehicle in vehicles
                    if vehicle.track_id is not None
                }
            )
            now = time.perf_counter()
            instantaneous = 1.0 / max(now - last_tick, 0.0001)
            smoothed_fps = (
                instantaneous
                if smoothed_fps == 0
                else (smoothed_fps * 0.9 + instantaneous * 0.1)
            )
            last_tick = now
            visibility_condition = (
                quality.condition.value if camera_stability.stable else "CAMERA_MOVED"
            )
            self._draw_summary(
                annotated,
                occupied,
                vacant,
                unknown,
                active_tracks,
                smoothed_fps,
                visibility_condition,
            )
            self._publish(
                annotated,
                total=len(self.occupancy.spaces),
                occupied=occupied,
                vacant=vacant,
                unknown=unknown,
                active_tracks=active_tracks,
                fps=round(smoothed_fps, 1),
                running=True,
                message=(
                    f"{quality.condition.value} — {quality.reason}"
                    if camera_stability.stable
                    else f"CAMERA_MOVED — {camera_stability.reason}"
                ),
                detection_mode=(
                    "MobileNetV3 slots"
                    if self.slot_classifier is not None
                    else ("Overhead visual" if using_fallback else "YOLO/ByteTrack")
                ),
                weather_condition=visibility_condition,
                quality=quality.as_dict(),
                camera_stability=camera_stability.as_dict(),
                slot_predictions=classifier_predictions,
                spaces=self.occupancy.status_rows(video_time),
            )
            remaining = frame_interval - (time.perf_counter() - cycle_start)
            if remaining > 0:
                self._stop.wait(remaining)

        capture.release()
        with self._lock:
            self.state["running"] = False
            self.state["message"] = (
                "Video ended" if not self._stop.is_set() else "Stopped"
            )

    @staticmethod
    def _draw_summary(
        frame,
        occupied: int,
        vacant: int,
        unknown: int,
        tracks: int,
        fps: float,
        condition: str,
    ) -> None:
        text = (
            f"Vacant: {vacant}  Occupied: {occupied}  Unknown: {unknown}  "
            f"Tracks: {tracks}  FPS: {fps:.1f}  Visibility: {condition}"
        )
        cv2.rectangle(
            frame,
            (12, 12),
            (min(frame.shape[1] - 12, 1000), 52),
            (20, 20, 20),
            -1,
        )
        cv2.putText(
            frame,
            text,
            (24, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )

    def _publish(self, frame, **updates) -> None:
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ok:
            return
        with self._lock:
            self.latest_frame = encoded.tobytes()
            self.state.update(updates)

    def status(self) -> dict:
        with self._lock:
            return dict(self.state)

    def frame(self) -> bytes | None:
        with self._lock:
            return self.latest_frame

    def mjpeg_stream(self):
        while not self._stop.is_set():
            frame = self.frame()
            if frame:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
            time.sleep(0.04)
