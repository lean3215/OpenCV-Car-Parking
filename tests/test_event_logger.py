from datetime import datetime, timedelta, timezone

from parking.event_logger import EventLogger


def test_csv_files_are_created_and_events_not_duplicated(tmp_path):
    logger = EventLogger(tmp_path / "events.csv", tmp_path / "sessions.csv")
    assert (tmp_path / "events.csv").exists()
    assert (tmp_path / "sessions.csv").exists()
    first = logger.log_event("SLOT_OCCUPIED", "A01", 12, "car")
    duplicate = logger.log_event("SLOT_OCCUPIED", "A01", 12, "car")
    assert first is not None
    assert duplicate is None
    assert len(logger.events()) == 1


def test_parking_duration_is_calculated(tmp_path):
    logger = EventLogger(tmp_path / "events.csv", tmp_path / "sessions.csv")
    start = datetime(2026, 7, 28, 13, 10, tzinfo=timezone.utc)
    logger.start_session("A03", 12, "car", start)
    completed = logger.complete_session("A03", start + timedelta(seconds=750))
    assert completed is not None
    assert completed["duration_seconds"] == "750"
    assert completed["status"] == "COMPLETED"
    assert logger.sessions()[0]["end_time"]


def test_active_sessions_are_interrupted_on_restart(tmp_path):
    logger = EventLogger(tmp_path / "events.csv", tmp_path / "sessions.csv")
    start = datetime(2026, 7, 28, 13, 10, tzinfo=timezone.utc)
    logger.start_session("A03", 12, "car", start)
    interrupted = logger.interrupt_active_sessions(start + timedelta(seconds=20))
    assert interrupted[0]["status"] == "INTERRUPTED"
    assert interrupted[0]["duration_seconds"] == "20"
