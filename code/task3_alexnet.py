import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from keras.applications import VGG16
from keras.models import Sequential
from keras.layers import Flatten, Dense, Dropout
from keras.utils import to_categorical
from keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
# ML / DS libraries
import pandas as pd
import tensorflow as tf
from tensorflow.keras.layers import Dense, Conv2D, BatchNormalization, Dropout, Flatten, Activation, Lambda
from tensorflow.keras.layers.experimental.preprocessing import Resizing
from tensorflow.keras.metrics import CategoricalAccuracy, FalseNegatives, FalsePositives
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.callbacks import Callback
# image processing
from PIL import Image
import cv2
from keras.callbacks import EarlyStopping
# visualizers
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import os
import re
from scipy.ndimage import rotate
from matplotlib.image import imread
from skimage.transform import warp, AffineTransform, ProjectiveTransform


# Load the training and testing data
train_images = pd.read_csv('csvTrainImages 13440x1024.csv', header=None).values
train_labels = pd.read_csv('csvTrainLabel 13440x1.csv', header=None).values
test_images = pd.read_csv('csvTestImages 3360x1024.csv', header=None).values
test_labels = pd.read_csv('csvTestLabel 3360x1.csv', header=None).values

# Reshape the data
# Assuming the images are 32x32 pixels
train_images = train_images.reshape(-1, 32, 32, 1)
test_images = test_images.reshape(-1, 32, 32, 1)

# Normalize pixel values to be between 0 and 1
train_images = train_images / 255.0
test_images = test_images / 255.0
num_unique_classes = np.unique(train_labels).shape[0]

# Convert labels to one-hot encoding
train_labels = to_categorical(
    train_labels % num_unique_classes, num_classes=num_unique_classes)
test_labels = to_categorical(
    test_labels % num_unique_classes, num_classes=num_unique_classes)
# Split the training data into training and validation sets
train_images, val_images, train_labels, val_labels = train_test_split(
    train_images, train_labels, test_size=0.2, random_state=42
)


class TestCallback(Callback):
    def __init__(self, test_data):
        self.test_data = test_data
        self.test_loss = []
        self.test_accuracy = []

    def on_epoch_end(self, epoch, logs=None):
        x, y = self.test_data
        test_loss, test_accuracy = self.model.evaluate(x, y, verbose=0)
        self.test_loss.append(test_loss)
        self.test_accuracy.append(test_accuracy)
        print(
            f'\nTesting loss: {test_loss:.4f}, test accuracy: {test_accuracy:.4f}')


# Initialize the custom callback with test data
test_callback = TestCallback((test_images, test_labels))
cb = ModelCheckpoint(
    filepath="alexNet_model_weights.h5",
    save_weights_only=True,
    monitor='val_loss',
    mode='min',
    save_best_only=True)

alexNet_model = Sequential()
alexNet_model.add(
    Resizing(224, 224, interpolation="bilinear",  input_shape=(32, 32, 1)))
alexNet_model.add(Conv2D(96, 11, strides=4, padding='same'))
alexNet_model.add(Lambda(tf.nn.local_response_normalization))
alexNet_model.add(Activation('relu'))
alexNet_model.add(MaxPooling2D(3, strides=2))
alexNet_model.add(Conv2D(256, 5, strides=4, padding='same'))
alexNet_model.add(Lambda(tf.nn.local_response_normalization))
alexNet_model.add(Activation('relu'))
alexNet_model.add(MaxPooling2D(3, strides=2))
alexNet_model.add(Conv2D(384, 3, strides=4, padding='same'))
alexNet_model.add(Activation('relu'))
alexNet_model.add(Conv2D(384, 3, strides=4, padding='same'))
alexNet_model.add(Activation('relu'))
alexNet_model.add(Conv2D(256, 3, strides=4, padding='same'))
alexNet_model.add(Activation('relu'))
alexNet_model.add(Flatten())
alexNet_model.add(Dense(4096, activation='relu'))
alexNet_model.add(Dropout(0.5))
alexNet_model.add(Dense(4096, activation='relu'))
alexNet_model.add(Dropout(0.5))
alexNet_model.add(Dense(num_unique_classes, activation='softmax'))
alexNet_model.compile(loss='categorical_crossentropy',
                      optimizer='adam', metrics=['accuracy'])
alexNet_model.summary()


alexNet_history = alexNet_model.fit(train_images, train_labels, validation_data=(val_images, val_labels), batch_size=32, epochs=10,     callbacks=[cb, test_callback]
                                    )

# Evaluate the model on the test set
test_loss, test_acc = alexNet_model.evaluate(test_images, test_labels)
print(f'Test accuracy: {test_acc * 100:.2f}%')

# Plot the training history
plt.figure(figsize=(12, 8))

# Plot Training and Validation Loss
plt.subplot(2, 2, 1)
plt.plot(alexNet_history.history['loss'], label='Training Loss')
plt.plot(alexNet_history.history['val_loss'], label='Validation Loss')
plt.title('Training and Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

# Plot Training and Validation Accuracy
plt.subplot(2, 2, 2)
plt.plot(alexNet_history.history['accuracy'], label='Training Accuracy')
plt.plot(alexNet_history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()


# Plot Testing Accuracy vs. Epoch
plt.subplot(2, 2, 3)
plt.plot(range(1, len(test_callback.test_accuracy) + 1),
         test_callback.test_accuracy, label='Testing Accuracy')

plt.title('Testing Accuracy vs. Epoch')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.tight_layout()
plt.show()


# Create an ImageDataGenerator for data augmentation
datagen = ImageDataGenerator(
    rotation_range=10,
    horizontal_flip=True,
    zoom_range=0.2,
    fill_mode='nearest'
)
# Train the model and obtain the training history
history = alexNet_model.fit(
    datagen.flow(train_images, train_labels, batch_size=32),
    steps_per_epoch=len(train_images) // 32,
    epochs=20,
    validation_data=(val_images, val_labels),
    callbacks=[cb, test_callback]
)

# Evaluate the model on the test set
test_loss, test_acc = alexNet_model.evaluate(test_images, test_labels)
print(f'Test accuracy: {test_acc * 100:.2f}%')

# Plot the training history
plt.figure(figsize=(12, 4))

# Plot Training and Validation Loss
plt.subplot(2, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training and Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

# Plot Training and Validation Accuracy
plt.subplot(2, 2, 2)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()


# Plot Testing Accuracy vs. Epoch
plt.subplot(2, 2, 3)
plt.plot(range(1, len(test_callback.test_accuracy) + 1),
         test_callback.test_accuracy, label='Testing Accuracy')
plt.title('Testing Accuracy vs. Epoch')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()


plt.tight_layout()
plt.show()
