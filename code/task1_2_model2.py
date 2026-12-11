
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from keras.utils import to_categorical
import matplotlib.pyplot as plt
import os
from tensorflow.keras.callbacks import Callback
from tensorflow.keras.callbacks import Callback
import matplotlib.pyplot as plt
from keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization

# Load the training and testing data
train_images = pd.read_csv('csvTrainImages 13440x1024.csv', header=None).values
train_labels = pd.read_csv('csvTrainLabel 13440x1.csv', header=None).values
test_images = pd.read_csv('csvTestImages 3360x1024.csv', header=None).values
test_labels = pd.read_csv('csvTestLabel 3360x1.csv', header=None).values

# Reshape the data
train_images = train_images.reshape(-1, 32, 32, 1)
test_images = test_images.reshape(-1, 32, 32, 1)

# Normalize pixel values to be between 0 and 1
train_images = train_images / 255.0
test_images = test_images / 255.0

# Find the actual number of unique classes in the training labels
num_unique_classes = np.unique(train_labels).shape[0]

# Convert labels to one-hot encoding
train_labels = to_categorical(
    train_labels % num_unique_classes, num_classes=num_unique_classes)
test_labels = to_categorical(
    test_labels % num_unique_classes, num_classes=num_unique_classes)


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


early_stopping1 = EarlyStopping(
    monitor='val_loss',    # Monitor the validation loss
    patience=3,            # Stop training after 3 epochs if the validation loss does not improve
    verbose=1,             # Print a message when stopping
    # Restore model weights from the epoch with the best value of the monitored quantity
    restore_best_weights=True
)


# Split the training data into training and validation sets
train_images, val_images, train_labels, val_labels = train_test_split(
    train_images, train_labels, test_size=0.2, random_state=42
)


model2_task1 = Sequential([
    # Convolutional layers with increased filter count and added MaxPooling for dimensionality reduction
    Conv2D(64, (3, 3), activation='relu',
           padding='same', input_shape=(32, 32, 1)),
    BatchNormalization(),
    Conv2D(64, (3, 3), activation='relu', padding='same'),
    MaxPooling2D((2, 2)),
    Dropout(0.25),

    # Adding another conv block with more filters
    Conv2D(128, (3, 3), activation='relu', padding='same'),
    BatchNormalization(),
    Conv2D(128, (3, 3), activation='relu', padding='same'),
    MaxPooling2D((2, 2)),
    Dropout(0.25),

    # Flattening the convolved images for the dense layers
    Flatten(),

    # Fully connected layers
    Dense(2048, activation='relu', kernel_regularizer='l2'),
    Dropout(0.5),
    Dense(1024, activation='relu'),
    Dropout(0.5),
    Dense(512, activation='relu'),
    Dense(128, activation='relu'),
    Dense(64, activation='relu', kernel_regularizer='l2'),
    BatchNormalization(),

    # Output layer
    Dense(num_unique_classes, activation='softmax')
])

model2_task1.compile(loss='categorical_crossentropy',
                     optimizer='adam', metrics=['accuracy'])

model2_task1.summary()

# Compile the model
model2_task1.compile(
    optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train the model and obtain the training history
history1 = model2_task1.fit(
    train_images,
    train_labels,
    epochs=15,
    validation_data=(val_images, val_labels),
    # Include the custom callback here
    callbacks=[early_stopping1, test_callback]

)

# Evaluate the model on the test set
test_loss, test_acc = model2_task1.evaluate(test_images, test_labels)
print(f'Test accuracy: {test_acc * 100:.2f}%')

# Plot the training history
plt.figure(figsize=(12, 4))

# Plot Training and Validation Loss
plt.subplot(2, 2, 1)
plt.plot(history1.history['loss'], label='Training Loss')
plt.plot(history1.history['val_loss'], label='Validation Loss')
plt.title('Training and Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

# Plot Training and Validation Accuracy
plt.subplot(2, 2, 2)
plt.plot(history1.history['accuracy'], label='Training Accuracy')
plt.plot(history1.history['val_accuracy'], label='Validation Accuracy')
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
history = model2_task1.fit(
    datagen.flow(train_images, train_labels, batch_size=32),
    steps_per_epoch=len(train_images) // 32,
    epochs=15,
    validation_data=(val_images, val_labels),
    callbacks=[early_stopping1, test_callback]
)

# Evaluate the model on the test set
test_loss, test_acc = model2_task1.evaluate(test_images, test_labels)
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
