#!/usr/bin/env bash

CHKPT=${1:-outputs/best_model.h5}
OUT=${2:-outputs/saved_model}
python - <<PY
import tensorflow as tf
m = tf.keras.models.load_model('${CHKPT}')
m.save('${OUT}', include_optimizer=False)
print('SavedModel exported to ${OUT}')
PY
