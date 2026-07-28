"""Flask dashboard for the automated parking occupancy and tracking system."""

from __future__ import annotations

import atexit
import json
import logging
from pathlib import Path

from flask import Flask, Response, jsonify, render_template

from parking.video_processor import VideoProcessor

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)

app = Flask(__name__)
processor = VideoProcessor("config.json")


@app.get("/")
def dashboard():
    return render_template("dashboard.html")


@app.get("/video_feed")
def video_feed():
    return Response(
        processor.mjpeg_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/status")
def api_status():
    return jsonify(processor.status())


@app.get("/api/events")
def api_events():
    return jsonify(processor.logger.events(limit=50)[::-1])


@app.get("/api/sessions")
def api_sessions():
    return jsonify(processor.logger.sessions(active_only=True)[::-1])


atexit.register(processor.stop)


if __name__ == "__main__":
    with Path("config.json").open("r", encoding="utf-8") as file:
        settings = json.load(file).get("server", {})
    processor.start()
    app.run(
        host=settings.get("host", "127.0.0.1"),
        port=int(settings.get("port", 5000)),
        debug=bool(settings.get("debug", False)),
        threaded=True,
        use_reloader=False,
    )
