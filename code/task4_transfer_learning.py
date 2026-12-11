import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from keras.models import Sequential, load_model
from keras.layers import Dense, Dropout, Flatten
from keras.utils import to_categorical
from keras.preprocessing.image import ImageDataGenerator
from keras.optimizers import Adam
import matplotlib.pyplot as plt
#!pip install pyunpack patool
from keras.layers import BatchNormalization
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.metrics import TopKCategoricalAccuracy
from tensorflow.keras.callbacks import Callback
from keras.preprocessing.image import ImageDataGenerator

# from pyunpack import Archive


# Extract the .rar file
# Archive(rar_file_path).extractall(destination_dir)

# Now you should be able to read the CSV files from the extracted folder
train_images = pd.read_csv('csvTrainImages 13440x1024.csv', header=None).values
train_labels = pd.read_csv('csvTrainLabel 13440x1.csv', header=None).values
test_images = pd.read_csv('csvTestImages 3360x1024.csv', header=None).values
test_labels = pd.read_csv('csvTestLabel 3360x1.csv', header=None).values

# Reshape the data
# Assuming the images are 32x32 pixels and grayscale
train_images = train_images.reshape(-1, 32, 32, 1)
test_images = test_images.reshape(-1, 32, 32, 1)

# Duplicate the single channel to make it 3 channels for RGB
train_images = np.repeat(train_images, 3, axis=-1)
test_images = np.repeat(test_images, 3, axis=-1)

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


# Load your pre-trained model
# Define custom metric if it's not a standard one
def top_3_categorical_accuracy(y_true, y_pred):
    return TopKCategoricalAccuracy(k=3)(y_true, y_pred)


# Load your pre-trained model with custom objects
pretrained_model = load_model('model.h5',
                              custom_objects={'top_3_categorical_accuracy': top_3_categorical_accuracy})

# Create a new Sequential model
model = Sequential()

# Add layers from the pre-trained model up to the desired point
# Exclude the last 3 layers (flatten, dense_2, dropout_3)
for layer in pretrained_model.layers[:-3]:
    model.add(layer)

# Add new layers for the new task
model.add(Dense(128, activation='relu', name='dense_2_new'))
model.add(Dropout(0.5, name='dropout_3_new'))

# Change output layer for new classification task
model.add(Dense(28, activation='softmax', name='dense_output'))

# Print the modified model summary
model.summary()
# Compile the model with Adam optimizer
model.compile(optimizer=Adam(learning_rate=0.001),
              loss='categorical_crossentropy', metrics=['accuracy'])


# Fine-tune the pre-trained model
history = model.fit(
    train_images, train_labels,
    steps_per_epoch=len(train_images) / 32,
    epochs=22,  # Adjust as needed
    validation_data=(val_images, val_labels),
    callbacks=[test_callback]

)

# Evaluate the fine-tuned model on the test set
test_loss, test_acc = model.evaluate(test_images, test_labels)
print(f'Test accuracy: {test_acc * 100:.2f}%')

# Save the fine-tuned model
model.save('fine_tuned_model.h5')

# Plot the training history
plt.figure(figsize=(12, 8))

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


# Data Augmentation
datagen = ImageDataGenerator(
    rotation_range=10,
    zoom_range=0.2
    #     horizontal_flip=True,
    #     fill_mode='nearest'
)

# Fine-tune the pre-trained model
history = model.fit(
    datagen.flow(train_images, train_labels, batch_size=16),
    steps_per_epoch=len(train_images) / 32,
    epochs=22,  # Adjust as needed
    validation_data=(val_images, val_labels),
    callbacks=[test_callback]

)

# Evaluate the fine-tuned model on the test set
test_loss, test_acc = model.evaluate(test_images, test_labels)
print(f'Test accuracy: {test_acc * 100:.2f}%')

# Save the fine-tuned model
model.save('fine_tuned_model.h5')

# Plot the training history
plt.figure(figsize=(12, 8))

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
