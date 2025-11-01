import argparse, yaml, os
import numpy as np
import tensorflow as tf
from .data import dataset_from_directory
from sklearn.metrics import classification_report, confusion_matrix
from .utils import make_logger, save_json

logger = make_logger('evaluate')

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=str, default='configs/config.yaml')
    p.add_argument('--model', type=str, required=True)
    return p.parse_args()

def main():
    args = parse_args()
    cfg = yaml.safe_load(open(args.config))
    val_ds = dataset_from_directory(cfg['data']['val_dir'], img_size=tuple(cfg['data']['img_size']), batch_size=cfg['data']['batch_size'], shuffle=False)
    class_names = val_ds.class_names
    model = tf.keras.models.load_model(args.model)
    y_true, y_pred = [], []
    for Xb, yb in val_ds:
        preds = model.predict(Xb)
        y_true.extend(yb.numpy().tolist())
        y_pred.extend(np.argmax(preds, axis=1).tolist())
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    cm = confusion_matrix(y_true, y_pred).tolist()
    save_json('outputs/eval_report.json', report)
    save_json('outputs/confusion_matrix.json', cm)
    logger.info("Evaluation saved to outputs/")

if __name__ == '__main__':
    main()
