import argparse, json, numpy as np, cv2
import tensorflow as tf
from pathlib import Path

def read_image_rgb(path, img_size=(224,224)):
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, img_size)
    img = img.astype('float32') / 255.0
    return img

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--image', required=True)
    p.add_argument('--class_names', default='outputs/class_names.json')
    args = p.parse_args()
    model = tf.keras.models.load_model(args.model)
    with open(args.class_names) as f:
        classes = json.load(f)
    img = read_image_rgb(args.image, img_size=tuple(model.input_shape[1:3]))
    pred = model.predict(img[None,...])[0]
    idx = int(pred.argmax())
    print({"label": classes[idx], "prob": float(pred[idx]), "all": pred.tolist()})

if __name__ == '__main__':
    main()
