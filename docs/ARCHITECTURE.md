# Architecture

## Runtime data flow

```text
OpenCV VideoCapture
        |
        v
Frame quality + fixed-camera stability checks
        |
        v
Condition-specific preprocessing
        |
        +--> MobileNetV3 slot classifier (default for this camera)
        |
        +--> YOLO + ByteTrack (available for a suitable aerial model)
        |
        +--> Appearance fallback
        |
        v
Vehicle/slot association
        |
        v
Temporal occupancy state machine
        |
        +--> Annotated MJPEG frame
        +--> Flask JSON status
        +--> CSV events and parking sessions
```

The Flask routes do not process video. One background `VideoProcessor` owns the
capture and publishes the most recent encoded frame and state.

## Occupancy states

- `VACANT`: no confirmed vehicle evidence.
- `OCCUPIED_CANDIDATE`: evidence exists but has not satisfied confirmation.
- `OCCUPIED`: stationary vehicle evidence is confirmed.
- `VACANT_CANDIDATE`: an occupied vehicle is temporarily missing.
- `UNKNOWN`: image quality or camera alignment is not trustworthy.

The overlay uses green, red, yellow, and gray respectively for the user-facing
vacant, occupied, vacancy-candidate, and unknown states.

## Main modules

| Module | Responsibility |
|---|---|
| `parking/video_processor.py` | Background capture and orchestration |
| `parking/weather.py` | Frame-quality classification |
| `parking/preprocessing.py` | Adaptive gamma, CLAHE, stretching, denoising |
| `parking/camera_stability.py` | Fixed-camera registration checks |
| `parking/slot_classifier.py` | Optional MobileNetV3 slot inference |
| `parking/detector.py` | YOLO/ByteTrack adapter |
| `parking/overhead_fallback.py` | Lightweight overhead appearance fallback |
| `parking/occupancy.py` | Association, temporal confirmation, state changes |
| `parking/event_logger.py` | Thread-safe events and sessions CSV storage |
| `parking/parking_spaces.py` | Polygon geometry, scaling, persistence |

## Repository assets

`models/slot_mobilenet_v3.pt` is retained because it is small enough for GitHub
and allows the supplied camera configuration to use the trained classifier.
Videos, extracted crop datasets, downloaded YOLO weights, runtime history, and
evaluation predictions are local artifacts excluded by `.gitignore`.

