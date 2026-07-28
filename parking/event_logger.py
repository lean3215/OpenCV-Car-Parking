"""Thread-safe local CSV event and parking-session storage."""

from __future__ import annotations

import csv
import os
import threading
from datetime import datetime
from pathlib import Path


class EventLogger:
    EVENT_FIELDS = [
        "event_id",
        "timestamp",
        "event_type",
        "slot_id",
        "track_id",
        "vehicle_class",
        "description",
    ]
    SESSION_FIELDS = [
        "session_id",
        "slot_id",
        "track_id",
        "vehicle_class",
        "start_time",
        "end_time",
        "duration_seconds",
        "status",
    ]

    def __init__(
        self,
        events_file: str | Path = "data/events.csv",
        sessions_file: str | Path = "data/parking_sessions.csv",
    ):
        self.events_file = Path(events_file)
        self.sessions_file = Path(sessions_file)
        self.events_file.parent.mkdir(parents=True, exist_ok=True)
        self.sessions_file.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self._ensure_file(self.events_file, self.EVENT_FIELDS)
        self._ensure_file(self.sessions_file, self.SESSION_FIELDS)

    @staticmethod
    def _ensure_file(path: Path, fields: list[str]) -> None:
        if path.exists() and path.stat().st_size > 0:
            return
        with path.open("w", newline="", encoding="utf-8") as file:
            csv.DictWriter(file, fieldnames=fields).writeheader()

    @staticmethod
    def _read(path: Path) -> list[dict[str, str]]:
        with path.open("r", newline="", encoding="utf-8") as file:
            return list(csv.DictReader(file))

    @staticmethod
    def _iso(timestamp: datetime | None = None) -> str:
        return (timestamp or datetime.now().astimezone()).isoformat(timespec="seconds")

    @staticmethod
    def _next_id(prefix: str, rows: list[dict], field: str) -> str:
        numbers = []
        for row in rows:
            try:
                numbers.append(int(row[field].split("-")[-1]))
            except (KeyError, ValueError):
                pass
        return f"{prefix}-{max(numbers, default=0) + 1:03d}"

    def log_event(
        self,
        event_type: str,
        slot_id: str = "",
        track_id: int | str | None = None,
        vehicle_class: str = "",
        description: str = "",
        timestamp: datetime | None = None,
    ) -> dict[str, str] | None:
        with self.lock:
            rows = self._read(self.events_file)
            track = "" if track_id is None else str(track_id)
            if rows:
                last = rows[-1]
                if (
                    last["event_type"] == event_type
                    and last["slot_id"] == slot_id
                    and last["track_id"] == track
                ):
                    return None
            row = {
                "event_id": self._next_id("EVT", rows, "event_id"),
                "timestamp": self._iso(timestamp),
                "event_type": event_type,
                "slot_id": slot_id,
                "track_id": track,
                "vehicle_class": vehicle_class,
                "description": description,
            }
            with self.events_file.open("a", newline="", encoding="utf-8") as file:
                csv.DictWriter(file, fieldnames=self.EVENT_FIELDS).writerow(row)
            return row

    def start_session(
        self,
        slot_id: str,
        track_id: int | str,
        vehicle_class: str,
        timestamp: datetime | None = None,
    ) -> dict[str, str]:
        with self.lock:
            rows = self._read(self.sessions_file)
            active = next(
                (
                    row
                    for row in rows
                    if row["slot_id"] == slot_id and row["status"] == "ACTIVE"
                ),
                None,
            )
            if active:
                return active
            row = {
                "session_id": self._next_id("SES", rows, "session_id"),
                "slot_id": slot_id,
                "track_id": str(track_id),
                "vehicle_class": vehicle_class,
                "start_time": self._iso(timestamp),
                "end_time": "",
                "duration_seconds": "",
                "status": "ACTIVE",
            }
            with self.sessions_file.open("a", newline="", encoding="utf-8") as file:
                csv.DictWriter(file, fieldnames=self.SESSION_FIELDS).writerow(row)
            return row

    def complete_session(
        self, slot_id: str, timestamp: datetime | None = None
    ) -> dict[str, str] | None:
        end = timestamp or datetime.now().astimezone()
        with self.lock:
            rows = self._read(self.sessions_file)
            completed = None
            for row in rows:
                if row["slot_id"] == slot_id and row["status"] == "ACTIVE":
                    start = datetime.fromisoformat(row["start_time"])
                    row["end_time"] = self._iso(end)
                    row["duration_seconds"] = str(
                        max(0, int((end - start).total_seconds()))
                    )
                    row["status"] = "COMPLETED"
                    completed = row
                    break
            if completed is not None:
                self._rewrite_sessions(rows)
            return completed

    def interrupt_active_sessions(
        self, timestamp: datetime | None = None
    ) -> list[dict[str, str]]:
        end = timestamp or datetime.now().astimezone()
        with self.lock:
            rows = self._read(self.sessions_file)
            interrupted = []
            for row in rows:
                if row["status"] != "ACTIVE":
                    continue
                start = datetime.fromisoformat(row["start_time"])
                row["end_time"] = self._iso(end)
                row["duration_seconds"] = str(
                    max(0, int((end - start).total_seconds()))
                )
                row["status"] = "INTERRUPTED"
                interrupted.append(row.copy())
            if interrupted:
                self._rewrite_sessions(rows)
            return interrupted

    def _rewrite_sessions(self, rows: list[dict[str, str]]) -> None:
        temporary = self.sessions_file.with_suffix(".csv.tmp")
        with temporary.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=self.SESSION_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, self.sessions_file)

    def events(self, limit: int | None = None) -> list[dict[str, str]]:
        with self.lock:
            rows = self._read(self.events_file)
        return rows[-limit:] if limit else rows

    def sessions(self, active_only: bool = False) -> list[dict[str, str]]:
        with self.lock:
            rows = self._read(self.sessions_file)
        return (
            [row for row in rows if row["status"] == "ACTIVE"] if active_only else rows
        )
