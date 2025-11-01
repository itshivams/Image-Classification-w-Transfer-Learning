import cv2
import numpy as np

def random_flip(img):
    if np.random.rand() < 0.5:
        img = cv2.flip(img, 1)
    return img

def random_brightness(img, max_delta=32):
    if np.random.rand() < 0.5:
        delta = np.random.uniform(-max_delta, max_delta)
        img = img.astype(np.float32) + delta
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img

def random_rotation(img, max_angle=15):
    if np.random.rand() < 0.5:
        h, w = img.shape[:2]
        ang = np.random.uniform(-max_angle, max_angle)
        M = cv2.getRotationMatrix2D((w/2, h/2), ang, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    return img

def cv_augment(img, size=(224,224)):
    """Apply a sequence of augmentations to a BGR uint8 image (OpenCV)."""
    img = random_flip(img)
    img = random_rotation(img)
    img = random_brightness(img)
    img = cv2.resize(img, size)
    return img
