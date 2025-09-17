# Dental Disease Detection (Multi-Class Model Training)
# This script trains a CNN to classify images into multiple dental condition categories.

# --- 1. IMPORTS ---
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib.pyplot as plt
import os

# --- 2. CONFIGURATION ---
# Image dimensions
IMG_WIDTH = 224
IMG_HEIGHT = 224
BATCH_SIZE = 32

# Dataset path
# IMPORTANT: Your dataset must be organized in this structure.
# Keras will read the folders in alphabetical order to label the classes.
# /dataset/
#   ├── train/
#   │   ├── Calculus/
#   │   │   ├── img1.jpg
#   │   │   └── ...
#   │   ├── Gingivitis/
#   │   ├── Healthy/
#   │   ├── Hypodontia/
#   │   └── Mouth_Ulcer/
#   └── validation/
#       ├── Calculus/
#       ├── Gingivitis/
#       ├── Healthy/
#       ├── Hypodontia/
#       └── Mouth_Ulcer/
DATASET_DIR = 'dataset'
TRAIN_DIR = os.path.join(DATASET_DIR, 'train')
VALIDATION_DIR = os.path.join(DATASET_DIR, 'validation')

# Model output file
MODEL_OUTPUT_PATH = 'dental_multiclass_model.h5'

# --- 3. DATA PREPARATION & AUGMENTATION ---
print("Setting up data generators with augmentation...")
# Data augmentation for the training set to improve model generalization
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

# Only rescale validation data (no augmentation)
validation_datagen = ImageDataGenerator(rescale=1./255)

# Create data generators from the directories
train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_WIDTH, IMG_HEIGHT),
    batch_size=BATCH_SIZE,
    class_mode='categorical' # Use 'categorical' for multi-class classification
)

validation_generator = validation_datagen.flow_from_directory(
    VALIDATION_DIR,
    target_size=(IMG_WIDTH, IMG_HEIGHT),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

# --- 4. CNN MODEL DEFINITION ---
print("Building the CNN model...")
# Define the number of classes based on the folders found by the generator
NUM_CLASSES = len(train_generator.class_indices)
print(f"Found {NUM_CLASSES} classes: {list(train_generator.class_indices.keys())}")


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
    # Use 'softmax' for multi-class classification
    Dense(NUM_CLASSES, activation='softmax')
])

# Compile the model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy', # Use 'categorical_crossentropy' for multi-class
    metrics=['accuracy']
)

model.summary()


# --- 5. MODEL TRAINING ---
print("\nStarting model training...")

# Callbacks for more robust training
# Stop training early if validation loss doesn't improve
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
# Save the best version of the model during training
model_checkpoint = ModelCheckpoint(MODEL_OUTPUT_PATH, save_best_only=True, monitor='val_loss')


history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // BATCH_SIZE,
    epochs=50, # Increase epochs for better training, early stopping will prevent overfitting
    validation_data=validation_generator,
    validation_steps=validation_generator.samples // BATCH_SIZE,
    callbacks=[early_stopping, model_checkpoint]
)

print(f"\nTraining complete. Best model saved to '{MODEL_OUTPUT_PATH}'.")


# --- 6. VISUALIZE TRAINING RESULTS ---
def plot_history(history_data):
    acc = history_data.history['accuracy']
    val_acc = history_data.history['val_accuracy']
    loss = history_data.history['loss']
    val_loss = history_data.history['val_loss']
    epochs = range(1, len(acc) + 1)

    plt.figure(figsize=(14, 5))

    # Plot Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs, acc, 'bo-', label='Training accuracy')
    plt.plot(epochs, val_acc, 'ro-', label='Validation accuracy')
    plt.title('Training and validation accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    # Plot Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs, loss, 'bo-', label='Training loss')
    plt.plot(epochs, val_loss, 'ro-', label='Validation loss')
    plt.title('Training and validation loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.show()

print("\nPlotting training history...")
plot_history(history)

