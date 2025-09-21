from common import (
    IMG_HEIGHT,
    IMG_WIDTH,
    fit_model,
    get_train_and_valid_datasets,
    plot_model,
)
import tensorflow as tf
from tensorflow.keras import layers

train_ds, valid_ds = get_train_and_valid_datasets(False)


# Followed the guide here: https://www.analyticsvidhya.com/blog/2021/08/how-to-code-your-resnet-from-scratch-in-tensorflow/
# to build this network
def identity_block(x, filters):
    """Identity block with residual connection"""
    x_skip = x
    # Layer 1
    x = layers.Conv2D(filters, (3, 3), padding="same")(x)
    x = layers.BatchNormalization(axis=3)(x)
    x = layers.Activation("relu")(x)
    # Layer 2
    x = layers.Conv2D(filters, (3, 3), padding="same")(x)
    x = layers.BatchNormalization(axis=3)(x)
    # Add residue
    x = layers.Add()([x, x_skip])
    x = layers.Activation("relu")(x)
    return x


def convolutional_block(x, filters):
    """Convolutional block with residual connection and downsampling"""
    x_skip = x
    # Layer 1
    x = layers.Conv2D(filters, (3, 3), padding="same", strides=(2, 2))(x)
    x = layers.BatchNormalization(axis=3)(x)
    x = layers.Activation("relu")(x)
    # Layer 2
    x = layers.Conv2D(filters, (3, 3), padding="same")(x)
    x = layers.BatchNormalization(axis=3)(x)
    # Process residue with conv(1,1)
    x_skip = layers.Conv2D(filters, (1, 1), strides=(2, 2))(x_skip)
    # Add residue
    x = layers.Add()([x, x_skip])
    x = layers.Activation("relu")(x)
    return x


def create_resnet_model():
    """Create a ResNet-like model for cancer detection"""
    # Step 1: Setup input layer
    input_layer = layers.Rescaling(1.0 / 255, input_shape=(IMG_HEIGHT, IMG_WIDTH, 3))(
        layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))
    )
    x = layers.ZeroPadding2D((3, 3))(input_layer)

    # Step 2: Initial conv layer with max pooling
    x = layers.Conv2D(64, kernel_size=7, strides=2, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPool2D(pool_size=3, strides=2, padding="same")(x)

    # Step 3: Add ResNet blocks
    block_layers = [3, 4, 6, 3]
    filters = 64

    for i, num_blocks in enumerate(block_layers):
        if i > 0:
            # Increase filter size and add convolutional block for downsampling
            filters *= 2
            x = convolutional_block(x, filters)
            num_blocks -= 1  # One block is already added

        # Add identity blocks
        for _ in range(num_blocks):
            x = identity_block(x, filters)

    # Step 4: Final dense layers
    x = layers.AveragePooling2D((2, 2), padding="same")(x)
    x = layers.Flatten()(x)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.Dense(1, activation="sigmoid")(x)

    return tf.keras.models.Model(inputs=input_layer, outputs=x, name="resnet_like")


# Create and train the model
model = create_resnet_model()
history = fit_model(model, "resnet_like", train_ds, valid_ds)
plot_model(history, "resnet_like")
