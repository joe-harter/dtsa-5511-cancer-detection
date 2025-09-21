import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import time
from datetime import datetime

DATA_DIR = "./data/"
TRAIN_DATA_DIR = f"{DATA_DIR}train/"
TEST_DATA_DIR = f"{DATA_DIR}test/"
IMG_HEIGHT = 96
IMG_WIDTH = 96
BATCH_SIZE = 32


def get_model_name(model_name):
    """
    Get the full model name with .keras extension as that's how the model files are saved
    """
    if model_name[-6:] == ".keras":
        return model_name
    else:
        return model_name + ".keras"


def get_train_and_valid_datasets(demo=False):
    """Load training and validation datasets from directory"""
    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DATA_DIR,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        labels="inferred",
    )
    valid_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DATA_DIR,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        labels="inferred",
    )

    # Optimize loading from disk for performance
    AUTOTUNE = tf.data.AUTOTUNE

    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    valid_ds = valid_ds.cache().prefetch(buffer_size=AUTOTUNE)

    if demo:
        train_ds = train_ds.take(1000).cache()
        valid_ds = valid_ds.take(100).cache()
    return train_ds, valid_ds


es_callback = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3)


def fit_model(model, model_name, train_ds, valid_ds, optimizer="adam"):
    """Compile and fit the model, save training history and model weights"""
    model.compile(
        optimizer=optimizer,
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=["accuracy"],
    )

    checkpoint_path = f"./data/train/{model_name}-{{epoch:04d}}.weights.h5"
    checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_path, save_weights_only=True, verbose=1
    )

    # Track training time
    start_time = time.time()
    history = model.fit(
        train_ds,
        epochs=10,
        validation_data=valid_ds,
        callbacks=[es_callback, checkpoint_callback],
    )
    end_time = time.time()
    training_time = end_time - start_time

    model.save(f"{DATA_DIR}model_saves/{model_name}.keras")

    # Add line to model_runs.csv that contains the date, final accuracy, validation accuracy and total training time
    current_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    final_accuracy = history.history["accuracy"][-1]
    final_val_accuracy = history.history["val_accuracy"][-1]

    with open(f"{DATA_DIR}model_runs.csv", "a") as f:
        f.write(
            f"{current_date},{model_name},{final_accuracy:.4f},{final_val_accuracy:.4f},{training_time:.2f}\n"
        )
    return history


def plot_model(history, model_name):
    """Plot training and validation accuracy and save to file"""
    # Create x-axis starting from 1 instead of 0 (treat 0th epoch as epoch 1)
    num_epochs = len(history.history["accuracy"])
    epochs = range(1, num_epochs + 1)

    plt.plot(epochs, history.history["accuracy"], label="accuracy")
    plt.plot(epochs, history.history["val_accuracy"], label="val_accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.ylim([0.5, 1])
    plt.xlim([1, 10])  # Always show x-axis from 1 to 10
    plt.legend(loc="lower right")
    plt.title(f"Model Accuracy: {model_name}")
    plt.savefig(f"{DATA_DIR}model_accuracy/{model_name}-accuracy.png")
    plt.close()


def test_model(model_name: str):
    """Evaluate the model on the test dataset and save predictions to CSV"""
    # Load the model
    model = tf.keras.models.load_model(
        f"{DATA_DIR}model_saves/{get_model_name(model_name)}"
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DATA_DIR,
        seed=42,
        image_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=BATCH_SIZE,
        labels=None,
        shuffle=False,
    )
    AUTOTUNE = tf.data.AUTOTUNE

    # Evaluate the model on the test dataset
    predictions = model.predict(test_ds)

    # output predictions to csv for submission
    ids = [file.split("/")[-1][:-4] for file in test_ds.file_paths]
    submission = pd.DataFrame({"id": ids, "label": predictions.flatten()})
    submission.to_csv(f"{DATA_DIR}submissions/{model_name}_submission.csv", index=False)
    tf.keras.utils.plot_model(
        model,
        to_file=f"{DATA_DIR}model_diagrams/{model_name}plot.png",
        show_shapes=True,
    )


def get_model_summary(model_name):
    """Load the model and return its summary"""
    model = tf.keras.models.load_model(
        f"{DATA_DIR}model_saves/{get_model_name(model_name)}"
    )
    return model.summary()
