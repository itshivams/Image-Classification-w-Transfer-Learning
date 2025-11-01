# Architecture

- Data ingestion: tf.data pipeline that uses OpenCV for robust reading and augmentations.
- Model: Transfer learning from TF Keras Applications (EfficientNetB0 by default).
- Training: Checkpoints, TensorBoard, and SavedModel export.
- Serving: FastAPI endpoint serving a SavedModel with JSON responses.
- Deployment: Dockerfile with Gunicorn + Uvicorn worker.
