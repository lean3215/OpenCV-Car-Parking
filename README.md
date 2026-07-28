# Automated Parking Lot Occupancy and Tracking System

A small university-level computer-vision application that monitors manually
marked parking spaces in a fixed-camera video. It detects supported road
vehicles with YOLOv8n, maintains temporary vehicle IDs with ByteTrack, confirms
parking through dwell time and low motion, and records slot events and sessions
in local CSV files.

The project is inspired by the visual simplicity of the
[Car Parking Space Counter Detector](https://github.com/creativekids11/Car-Parking-Space-Counter-Detector),
but occupancy is based on tracked vehicles rather than thresholded-pixel counts.
It adds lighting/contrast preprocessing and continuous vehicle tracking while
remaining deliberately compact.

## Installation

Python 3.10 or newer is required.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Ultralytics downloads `yolov8n.pt` on the first run if it is not already
available, so that first run needs internet access.

## Add a video and mark spaces

Place an MP4 file in `data/videos/` and set `video_source` in `config.json`, for
example:

```json
"video_source": "data/videos/carPark.mp4"
```

Then run:

```powershell
python parking_picker.py
```

A different video can be supplied directly:

```powershell
python parking_picker.py path\to\parking.mp4
```

Picker controls:

- Left click adds a polygon point.
- Enter finishes a polygon (four points are recommended).
- Right click deletes the space under the pointer.
- `S` saves to `data/parking_spaces.json`.
- `R` clears all spaces.
- `Q` or Escape exits.

IDs are assigned as `A01`, `A02`, and so on. Saved points are automatically
scaled when the configured processing resolution differs from the picker
frame. Spaces assume the camera remains fixed.

For a webcam, use `0` as `video_source`. An RTSP URL can also be used. Both are
opened through OpenCV `VideoCapture`. A local MP4 is recommended for the demo.

## Run the application

```powershell
python app.py
```

Open <http://127.0.0.1:5000>. One background thread processes the source; Flask
clients only read the latest annotated JPEG and state.

Routes:

- `GET /` — dashboard
- `GET /video_feed` — MJPEG video
- `GET /api/status` — live counts, FPS, tracks, and slots
- `GET /api/events` — recent events
- `GET /api/sessions` — parking sessions

Set `loop_video` to `false` to stop cleanly at the end instead of looping.

## Detection, preprocessing, and tracking

Each frame is assessed for brightness, contrast, focus, black/overexposed area,
and temporal change. It is classified as `NORMAL`, `DARK`, `OVEREXPOSED`,
`LOW_CONTRAST`, `NOISY`, or `UNUSABLE`. Processing is condition-specific:
gamma and CLAHE for darkness, gamma reduction for overexposure, CLAHE and mild
stretching for fog-like low contrast, and light denoising for noisy frames.
Settings are under `weather_quality` and `preprocessing` in `config.json`. Any
preprocessing failure falls back to the original frame.

Usable degraded frames use `bad_weather_confirmation_multiplier`, requiring
more evidence than clear weather. When frames become unusable, confirmed states
are frozen instead of incorrectly vacated. After `unknown_after_seconds`, bays
turn gray `UNKNOWN`. When visibility returns, the system waits
`recovery_confirmation_frames` before accepting changes.

YOLOv8n detects COCO cars, motorcycles, buses, and trucks. Ultralytics runs its
built-in ByteTrack tracker with persistent state and supplies track IDs. A
detection without an ID is drawn as unconfirmed and cannot begin a session.
Track IDs are temporary tracker identifiers, not permanent vehicle identities.

For a nearly straight-down camera, the standard COCO model may return no
detections because that viewpoint differs substantially from its training
images. When `overhead_fallback.enabled` is true and YOLO returns no vehicles,
the application uses internal texture and edge evidence inside each marked bay.
These observations still pass through dwell, movement, occupancy, and vacancy
confirmation, but their extra detection boxes are hidden to keep the parking
overlay uncluttered. Their internal IDs are stable slot-scoped observation IDs,
not ByteTrack vehicle identities. Adjust
`minimum_intensity_std` and `minimum_edge_ratio` in `config.json` if a different
surface or camera requires calibration.

## Occupancy confirmation and passing-vehicle rejection

A tracked vehicle is associated with a space when its centre or bottom-centre
lies inside the saved polygon. A slot does not become occupied from one frame.
The same track must:

- remain associated for the configured confirmation frame count;
- remain for at least the configured dwell time (1.5 seconds by default);
- show sufficiently small recent centre-point movement.

This usually rejects vehicles driving over or past a marked space. The compact
overlay uses green for vacant, red for occupied, yellow for
`VACANT_CANDIDATE`, and gray when image quality is insufficient. If an occupied
vehicle disappears briefly, the yellow vacancy-grace state preserves the
session.
Only prolonged absence confirms vacancy. Thresholds are in the `occupancy`
section of `config.json`.

## CSV data

`data/events.csv` stores confirmed `SLOT_OCCUPIED` and `SLOT_VACATED`
transitions plus source/model errors. It is not appended every frame.

`data/parking_sessions.csv` stores session ID, slot, temporary track ID, class,
start/end times, duration, and `ACTIVE` or `COMPLETED` status. Writes are
protected by a lock. Completion rewrites the file through a temporary file and
atomic replacement. No database is used.

If the application restarts while sessions are active, those sessions are
closed as `INTERRUPTED` rather than being left active indefinitely.

## Camera stability

The fixed-camera assumption is monitored with ORB reference features and robust
affine registration. Checks are sampled according to `camera_stability` in
`config.json` to avoid reducing playback speed. Material translation or
rotation makes image quality untrustworthy, freezes state transitions, and
eventually displays gray `UNKNOWN`. Small motion below the configured tolerance
is accepted.

## Build a MobileNetV3 slot classifier

The included configuration enables the trained checkpoint at
`models/slot_mobilenet_v3.pt`. To retrain it for another camera, extract,
label, train, and evaluate a new camera-specific dataset:

```powershell
python slot_dataset_tool.py extract --every-seconds 2
python slot_dataset_tool.py label
python train_slot_classifier.py --epochs 30 --batch-size 64
python evaluate_occupancy.py --ground-truth data/slot_dataset/manifest.csv
```

See [Training and Evaluation](docs/TRAINING.md) for controls, CPU/GPU training,
dataset splitting, metrics, and limitations. See
[Architecture](docs/ARCHITECTURE.md) for the runtime data flow and module map.

## Tests

Unit tests do not load YOLO or require a video:

```powershell
python -m compileall .
pytest
```

They cover configuration loading/scaling, polygon containment, temporal
confirmation, passing motion, occlusion grace, vacancy, weather quality,
camera movement, event de-duplication, restart interruption, CSV creation, and
duration calculation.

## Limitations

- The camera must remain fixed; there is no automatic recalibration.
- Parking spaces must be marked manually.
- Heavy rain, dense fog, extremely dark scenes, obstruction, and complete
  occlusion can reduce or prevent correct detection; the system reports
  `UNKNOWN` when measured visibility is insufficient.
- Long occlusions can cause ByteTrack to assign a new ID.
- The overhead visual fallback identifies occupied bays but cannot maintain a
  vehicle identity while it travels between bays; use a detector trained on
  aerial vehicles when continuous overhead tracking is required.
- Track IDs are temporary and are not licence-plate numbers.
- The application does not read licence plates or discover spaces automatically.
- It is a university prototype, not a safety-critical production system.

Weather robustness must be evaluated on held-out recordings from the actual
camera. Runtime safeguards do not make the system perfectly weather-proof.
Camera-specific aerial YOLO fine-tuning requires labelled day, night, rain, and
fog footage and is not included because no such labelled dataset was supplied.
