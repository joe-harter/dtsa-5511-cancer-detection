import tensorflow as tf
from tensorflow.keras.layers import (
    Conv2D,
    MaxPool2D,
    Dense,
    Input,
    concatenate,
    GlobalAveragePooling2D,
    Rescaling,
)
from tensorflow.keras.models import Model
from common import (
    IMG_HEIGHT,
    IMG_WIDTH,
    fit_model,
    get_train_and_valid_datasets,
    plot_model,
)

MODEL_NAME = "inception_like"

# Default initializers
KERNEL_INIT = tf.keras.initializers.glorot_uniform()
BIAS_INIT = tf.keras.initializers.Constant(value=0.2)


def conv2d_with_defaults(filters, kernel_size, strides=(1, 1), name=None):
    """Helper function to create Conv2D layer with default parameters"""
    return Conv2D(
        filters,
        kernel_size,
        padding="same",
        strides=strides,
        activation="relu",
        kernel_initializer=KERNEL_INIT,
        bias_initializer=BIAS_INIT,
        name=name,
    )


# Followed the guide here to build this: https://www.analyticsvidhya.com/blog/2018/10/understanding-inception-network-from-scratch/
# I reduced the number of layers and generally tried to reduce the number of parameters for local testing
def inception_module(
    x,
    filters_1x1,
    filters_3x3_reduce,
    filters_3x3,
    filters_5x5_reduce,
    filters_5x5,
    filters_pool_proj,
    name=None,
):
    """Inception module with multiple parallel convolution paths"""

    # 1x1 convolution branch
    conv_1x1 = conv2d_with_defaults(filters_1x1, (1, 1))(x)

    # 3x3 convolution branch (with 1x1 reduction)
    conv_3x3 = conv2d_with_defaults(filters_3x3_reduce, (1, 1))(x)
    conv_3x3 = conv2d_with_defaults(filters_3x3, (3, 3))(conv_3x3)

    # 5x5 convolution branch (with 1x1 reduction)
    conv_5x5 = conv2d_with_defaults(filters_5x5_reduce, (1, 1))(x)
    conv_5x5 = conv2d_with_defaults(filters_5x5, (5, 5))(conv_5x5)

    # Max pooling branch with 1x1 projection
    pool_proj = MaxPool2D((3, 3), strides=(1, 1), padding="same")(x)
    pool_proj = conv2d_with_defaults(filters_pool_proj, (1, 1))(pool_proj)

    # Concatenate all branches
    output = concatenate([conv_1x1, conv_3x3, conv_5x5, pool_proj], axis=3, name=name)
    return output


def create_inception_model():
    """Create an Inception-like model for cancer detection"""
    input_layer = Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3))
    x = Rescaling(1.0 / 255, input_shape=(IMG_HEIGHT, IMG_WIDTH, 3))(input_layer)
    # Initial convolution and pooling layers
    x = conv2d_with_defaults(64, (7, 7), strides=(2, 2), name="conv_1_7x7div2")(x)
    x = MaxPool2D((3, 3), padding="same", strides=(2, 2), name="max_pool_1_3x3div2")(x)

    # Additional convolution layers
    x = conv2d_with_defaults(64, (1, 1), name="conv_2a_3x3div1")(x)
    x = conv2d_with_defaults(192, (3, 3), name="conv_2b_3x3div1")(x)
    x = MaxPool2D((3, 3), padding="same", strides=(2, 2), name="max_pool_2_3x3div2")(x)

    # Inception modules
    x = inception_module(
        x,
        filters_1x1=64,
        filters_3x3_reduce=96,
        filters_3x3=128,
        filters_5x5_reduce=16,
        filters_5x5=32,
        filters_pool_proj=32,
        name="inception_3a",
    )

    x = inception_module(
        x,
        filters_1x1=128,
        filters_3x3_reduce=128,
        filters_3x3=192,
        filters_5x5_reduce=32,
        filters_5x5=96,
        filters_pool_proj=64,
        name="inception_3b",
    )

    # Final pooling and classification layers
    x = MaxPool2D((3, 3), padding="same", strides=(2, 2), name="max_pool_3_3x3div2")(x)
    x = GlobalAveragePooling2D(name="avg_pool_5_3x3div1")(x)
    x = Dense(1, activation="sigmoid", name="output")(x)

    return Model(input_layer, [x], name=MODEL_NAME)


# Create and train the model
model = create_inception_model()
train_ds, valid_ds = get_train_and_valid_datasets(False)
history = fit_model(model, MODEL_NAME, train_ds, valid_ds)
plot_model(history, MODEL_NAME)
