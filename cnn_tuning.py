import tensorflow as tf
import os
import time
import matplotlib.pyplot as plt
from common import (
    DATA_DIR,
    get_train_and_valid_datasets,
    fit_model,
    plot_model,
)
from intro_cnn import get_model

# This file runs multiple configurations of the intro CNN model to see how
# different parameters and optimizers affect training time and accuracy
MODEL_NAME = "introcnn"
train_ds, valid_ds = get_train_and_valid_datasets(False)

parameters = [((1, 1), (1, 1), 32), ((3, 3), (2, 2), 64), ((5, 5), (1, 1), 32)]
for ps in parameters:
    # turn paramaters into readable string e.g. 1x1-1x1-32
    param_str = f"{ps[0][0]}x{ps[0][1]}-{ps[1][0]}x{ps[1][1]}-{ps[2]}"
    model_name = MODEL_NAME + param_str
    history = fit_model(get_model(*ps), model_name, train_ds, valid_ds)
    plot_model(history, model_name)

quick_learn_adam = tf.keras.optimizers.Adam(learning_rate=0.0025)
optimizers = [quick_learn_adam, "SGD", "RMSprop"]
optimizer_names = ["Adam (0.0025)", "SGD", "RMSprop"]
training_times = []

# Time each run and then plot the time
for i, optimizer in enumerate(optimizers):
    start_time = time.time()
    model_name = f"{MODEL_NAME}-{optimizer_names[i]}"
    history = fit_model(
        get_model(*parameters[0]), model_name, train_ds, valid_ds, optimizer=optimizer
    )
    end_time = time.time()
    training_time = end_time - start_time
    training_times.append(training_time)
    print(f"Training time for {optimizer_names[i]}: {training_time:.2f} seconds")
    plot_model(history, model_name)

# Plot training times
plt.figure(figsize=(10, 6))
plt.bar(optimizer_names, training_times)
plt.title("Training Time Comparison Across Optimizers")
plt.xlabel("Optimizer")
plt.ylabel("Training Time (seconds)")
plt.xticks(rotation=45)
plt.tight_layout()

# Add value labels on top of bars
for i, time_val in enumerate(training_times):
    plt.text(
        i,
        time_val + max(training_times) * 0.01,
        f"{time_val:.1f}s",
        ha="center",
        va="bottom",
    )

plt.savefig(
    f"{DATA_DIR}/visualizations/optimizer_training_times.png",
    dpi=300,
    bbox_inches="tight",
)
plt.show()
