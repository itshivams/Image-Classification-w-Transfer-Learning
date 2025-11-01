import tensorflow as tf

def build_model(input_shape=(224,224,3), base_name='EfficientNetB0', num_classes=2, dropout=0.3, weights='imagenet', trainable_layers=10):
    base = getattr(tf.keras.applications, base_name)(
        include_top=False, weights=weights, input_shape=input_shape, pooling='avg'
    )
    # freeze all then unfreeze last `trainable_layers`
    if trainable_layers is None:
        trainable_layers = 0
    for layer in base.layers[:-trainable_layers]:
        layer.trainable = False
    for layer in base.layers[-trainable_layers:]:
        layer.trainable = True
    x = base.output
    x = tf.keras.layers.Dropout(dropout)(x)
    out = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
    model = tf.keras.Model(inputs=base.input, outputs=out)
    return model
