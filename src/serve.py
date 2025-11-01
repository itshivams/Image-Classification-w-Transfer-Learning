import os, json
from fastapi import FastAPI, File, UploadFile
import numpy as np
import tensorflow as tf
import cv2
from pydantic import BaseModel

app = FastAPI(title="Image Classifier")

MODEL = {"model": None, "classes": None}

class PredictResp(BaseModel):
    label: str
    prob: float
    all: list

def load_model(model_dir: str):
    model = tf.keras.models.load_model(model_dir)
    with open(os.path.join(model_dir if os.path.isdir(model_dir) else os.path.dirname(model_dir), 'class_names.json')) as f:
        classes = json.load(f)
    MODEL['model'] = model
    MODEL['classes'] = classes

@app.on_event("startup")
def startup_event():
    model_dir = os.environ.get('MODEL_DIR', 'outputs/saved_model')
    if os.path.exists(model_dir):
        load_model(model_dir)

@app.post("/predict", response_model=PredictResp)
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = MODEL['model'].input_shape[1:3]
    img = cv2.resize(img, (w,h)).astype('float32')/255.0
    preds = MODEL['model'].predict(np.expand_dims(img, 0))[0]
    idx = int(preds.argmax())
    return {"label": MODEL['classes'][idx], "prob": float(preds[idx]), "all": preds.tolist()}
