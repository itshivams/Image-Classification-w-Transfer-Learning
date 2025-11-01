# Image Classification with Transfer Learning 

Production-grade project for training and serving image classification models using transfer learning.
Includes:
- Transfer-learning training script (TensorFlow + Keras)
- OpenCV-powered augmentation
- Efficient, reproducible tf.data pipeline
- FastAPI model serving + Dockerfile
- Unit tests and CI workflow
- Config-driven design

## Quickstart (local)
1. Create virtualenv and install:
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
2. Organise dataset as:
   ```
   data/
     train/
       class_a/
       class_b/
     val/
       class_a/
       class_b/
   ```
3. Train:
   ```bash
   python src/train.py --config configs/config.yaml
   ```
4. Exported model saved under `outputs/` and serve with:
   ```bash
   python src/serve.py --model outputs/saved_model --host 0.0.0.0 --port 8080
   ```

## Contents
See `docs/` for architecture and API details.
