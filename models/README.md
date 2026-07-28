# Models

`slot_mobilenet_v3.pt` is the trained MobileNetV3-small slot classifier used by
the default configuration. It is retained because it is small enough for the
repository and allows the configured camera layout to run without retraining.

`training_metrics.json` records its dataset size, validation metrics, runtime
settings, and limitations.

The checkpoint is camera-specific. Train a replacement before using another
viewpoint or claiming weather generalization. Downloaded general YOLO weights
are excluded because Ultralytics can retrieve them when needed.

