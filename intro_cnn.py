from tensorflow.keras import datasets, layers, models
import matplotlib.pyplot as plt
from common import (
    IMG_HEIGHT,
    IMG_WIDTH,
    get_train_and_valid_datasets,
    fit_model,
    plot_model,
)


CHECKPOINT_PATH = "./data/train/introcnn-{epoch:04d}.weights.h5"
MODEL_NAME = "introcnn"


def get_model(filter_size=(3, 3), stride=(1, 1), start_filters=32):
    # Build the model
    model = models.Sequential()
    model.add(layers.Rescaling(1.0 / 255, input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)))
    model.add(
        layers.Conv2D(start_filters, filter_size, activation="relu", strides=stride)
    )
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(
        layers.Conv2D(start_filters * 2, filter_size, strides=stride, activation="relu")
    )
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(
        layers.Conv2D(start_filters * 2, filter_size, strides=stride, activation="relu")
    )
    model.add(layers.Flatten())
    model.add(layers.Dense(start_filters * 2, activation="relu"))
    model.add(layers.Dense(1, activation="sigmoid"))
    return model


def run_model():
    train_ds, valid_ds = get_train_and_valid_datasets(False)
    history = fit_model(get_model(), MODEL_NAME, train_ds, valid_ds)
    plot_model(history, MODEL_NAME)
