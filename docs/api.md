# Inference API

POST /predict
- multipart/form-data with `file` field.
- Returns JSON:
  {
    "label": "class_name",
    "prob": 0.93,
    "all": [0.06, 0.93, ...]
  }
