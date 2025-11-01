import os
import tempfile
import numpy as np
from src.infer import read_image_rgb
def test_read_image_rgb_with_fake(tmp_path):

    p = tmp_path / "img.jpg"
    import cv2
    img = (np.random.rand(224,224,3)*255).astype('uint8')
    cv2.imwrite(str(p), img)
    arr = read_image_rgb(str(p), img_size=(224,224))
    assert arr.shape == (224,224,3)
    assert arr.max() <= 1.0
