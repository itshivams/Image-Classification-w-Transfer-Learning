import os, argparse, yaml
import tensorflow as tf
from datetime import datetime
from .data import dataset_from_directory
from .model import build_model
from .utils import make_logger, save_json

logger = make_logger('train')

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=str, default='configs/config.yaml')
    return p.parse_args()

def main():
    args = parse_args()
    cfg = yaml.safe_load(open(args.config))
    tf.keras.utils.set_random_seed(cfg.get('seed', 42))
    img_size = tuple(cfg['data']['img_size'])
    batch_size = cfg['data']['batch_size']
    train_dir = cfg['data']['train_dir']
    val_dir = cfg['data']['val_dir']
    output_dir = cfg['training']['output_dir']
    os.makedirs(output_dir, exist_ok=True)

    train_ds = dataset_from_directory(train_dir, img_size=img_size, batch_size=batch_size, shuffle=True, augment_flag=True)
    val_ds = dataset_from_directory(val_dir, img_size=img_size, batch_size=batch_size, shuffle=False, augment_flag=False)
    num_classes = len(train_ds.class_names)
    save_json(os.path.join(output_dir, 'class_names.json'), train_ds.class_names)
    model = build_model(input_shape=img_size+(3,), base_name=cfg['model']['base'], num_classes=num_classes,
                        dropout=cfg['model']['dropout'], weights=cfg['model']['weights'], trainable_layers=cfg['model']['trainable_layers'])
    model.compile(optimizer=tf.keras.optimizers.Adam(cfg['training']['lr']),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    ckpt_path = os.path.join(output_dir, 'best_model.h5')
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(ckpt_path, save_best_only=cfg['training'].get('save_best_only', True), monitor='val_accuracy', mode='max'),
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        tf.keras.callbacks.TensorBoard(log_dir=os.path.join(output_dir, 'logs'))
    ]
    history = model.fit(train_ds, validation_data=val_ds, epochs=cfg['training']['epochs'], callbacks=callbacks)
    # save final model (SavedModel)
    saved_model_dir = os.path.join(output_dir, 'saved_model')
    model.save(saved_model_dir, include_optimizer=False)
    logger.info(f"Model saved to {saved_model_dir}")
    save_json(os.path.join(output_dir, 'history.json'), history.history)

if __name__ == '__main__':
    main()
