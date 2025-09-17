# Python script to train a CNN model specifically for Dental X-Ray images.

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
import matplotlib.pyplot as plt
import os

# --- 1. CONFIGURATION ---
# Image and training parameters
IMG_WIDTH, IMG_HEIGHT = 224, 224
BATCH_SIZE = 32
EPOCHS = 25 # Start with 25 and increase if needed

# --- UPDATED: DATASET STRUCTURE based on your folders ---
# The script will train on the data you have provided in this structure.
#
# /dataset_xray/
# |-- /train/
# |   |-- /Fractured Teeth/
# |   |   |-- xray01.jpg
# |   |   |-- ...
# |   |-- /Healthy Teeth/
# |   |   |-- ...
# |   |-- /Impacted Teeth/
# |   |   |-- ...
# |   |-- /Infection/
# |   |   |-- ...
# |
# |-- /validation/
# |   |-- /Fractured Teeth/
# |   |   |-- ...
# |   |-- /Healthy Teeth/
# |   |   |-- ...
# |   |-- /Impacted Teeth/
# |   |   |-- ...
# |   |-- /Infection/
# |   |   |-- ...

# Paths
TRAIN_DIR = 'dataset_xray/train'
VALIDATION_DIR = 'dataset_xray/validation'
MODEL_FILENAME = 'dental_xray_model.h5' # The output model file

# --- 2. DATA PREPARATION & AUGMENTATION ---
# Check if dataset directories exist
if not os.path.exists(TRAIN_DIR) or not os.path.exists(VALIDATION_DIR):
    print(f"ERROR: Dataset directory not found.")
    print(f"Please create the '{TRAIN_DIR}' and '{VALIDATION_DIR}' folders with your sorted images.")
    exit()

# Create an ImageDataGenerator for training data with augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

# Create an ImageDataGenerator for validation data (only rescaling)
validation_datagen = ImageDataGenerator(rescale=1./255)

# Create data generators from the directories
try:
    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=(IMG_WIDTH, IMG_HEIGHT),
        batch_size=BATCH_SIZE,
        class_mode='categorical'
    )

    validation_generator = validation_datagen.flow_from_directory(
        VALIDATION_DIR,
        target_size=(IMG_WIDTH, IMG_HEIGHT),
        batch_size=BATCH_SIZE,
        class_mode='categorical'
    )
except FileNotFoundError:
    print(f"Error: Make sure the training ('{TRAIN_DIR}') and validation ('{VALIDATION_DIR}') directories exist and are populated.")
    exit()


# Get the number of classes automatically from the generator
num_classes = len(train_generator.class_indices)
print(f"Detected {num_classes} X-ray classes: {list(train_generator.class_indices.keys())}")


# --- 3. BUILD THE CNN MODEL ---
model = Sequential([
    # Input Layer
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_WIDTH, IMG_HEIGHT, 3)),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),

    # Convolutional Block 2
    Conv2D(64, (3, 3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),
    
    # Convolutional Block 3
    Conv2D(128, (3, 3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),

    # Flattening and Dense Layers
    Flatten(),
    Dense(512, activation='relu'),
    BatchNormalization(),
    Dropout(0.5), # Dropout for regularization
    
    # Output Layer
    Dense(num_classes, activation='softmax') # Softmax for multi-class classification
])

# Compile the model
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()


# --- 4. TRAIN THE MODEL ---
print("\n--- Starting X-Ray Model Training ---")
history = model.fit(
    train_generator,
    steps_per_epoch=max(1, train_generator.samples // BATCH_SIZE),
    epochs=EPOCHS,
    validation_data=validation_generator,
    validation_steps=max(1, validation_generator.samples // BATCH_SIZE)
)
print("--- X-Ray Model Training Finished ---\n")


# --- 5. SAVE THE TRAINED MODEL ---
model.save(MODEL_FILENAME)
print(f"Trained X-ray model saved as '{MODEL_FILENAME}'")


# --- 6. VISUALIZE TRAINING HISTORY ---
def plot_training_history(history):
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(len(acc))

    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')
    
    plt.suptitle('X-Ray Model Training History')
    plt.show()

plot_training_history(history)

