import os
import tensorflow as tf
import numpy as np
import cv2
from functools import partial
from . import augment

AUTOTUNE = tf.data.AUTOTUNE

def read_image_opencv(path):
    """Read image bytes using OpenCV and return RGB uint8 array."""
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def _py_read_and_preprocess(path, label, img_size, augment_flag=False):
    # path: numpy bytes for tf.numpy_function
    path = path.decode('utf-8') if isinstance(path, (bytes, bytearray)) else str(path)
    img = read_image_opencv(path)
    if augment_flag:
        img = augment.cv_augment(img, size=tuple(img_size))
    else:
        img = cv2.resize(img, tuple(img_size))
    img = img.astype('float32') / 255.0
    return img, np.int32(label)

def dataset_from_directory(directory, img_size=(224,224), batch_size=32, shuffle=True, augment_flag=False, subset=None):
    """
    Expects directory structure:
      directory/class_a/*.jpg
      directory/class_b/*.jpg
    """
    classes = sorted([d for d in os.listdir(directory) if os.path.isdir(os.path.join(directory, d))])
    filepaths, labels = [], []
    for idx, cls in enumerate(classes):
        cls_dir = os.path.join(directory, cls)
        for fname in os.listdir(cls_dir):
            if fname.lower().endswith(('.jpg','.jpeg','.png','.bmp')):
                filepaths.append(os.path.join(cls_dir, fname))
                labels.append(idx)
    if not filepaths:
        raise ValueError(f"No images found in {directory}")
    ds = tf.data.Dataset.from_tensor_slices((filepaths, labels))
    if shuffle:
        ds = ds.shuffle(len(filepaths))
    map_fn = lambda p, l: tf.numpy_function(
        func=lambda x,y: _py_read_and_preprocess(x, y, img_size, augment_flag),
        inp=[p, l],
        Tout=[tf.float32, tf.int32]
    )
    ds = ds.map(map_fn, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(AUTOTUNE)
    ds.class_names = classes
    return ds
