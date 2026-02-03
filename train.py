"""
Tomato Leaf & Fruit Disease Detection - Training Script
Trains a custom CNN from scratch (NO pretrained models)
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import matplotlib.pyplot as plt

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Configuration
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 20
VALIDATION_SPLIT = 0.2
DATASET_PATH = "dataset_organized"  # Use dataset_organized if you ran prepare_dataset.py, or "dataset" if already flat
MODEL_PATH = "tomato_model.h5"

def create_custom_cnn(input_shape=(224, 224, 3), num_classes=11):
    """
    Create a custom CNN architecture from scratch
    No pretrained weights - trained from scratch
    """
    model = keras.Sequential([
        # First Convolutional Block
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape, padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Second Convolutional Block
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Third Convolutional Block
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Fourth Convolutional Block
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Fifth Convolutional Block
        layers.Conv2D(512, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(512, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Flatten and Dense Layers
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

def get_class_names(dataset_path):
    """
    Get class names from dataset directory structure
    ImageDataGenerator expects classes as subdirectories directly under dataset_path
    So we need to check if dataset_path contains class folders directly
    """
    classes = []
    
    # Check if dataset_path contains class folders directly
    if os.path.exists(dataset_path):
        for item in sorted(os.listdir(dataset_path)):
            item_path = os.path.join(dataset_path, item)
            if os.path.isdir(item_path):
                # Skip hidden directories
                if not item.startswith('.'):
                    classes.append(item)
    
    return sorted(classes)

def prepare_data_generators(dataset_path, img_size, batch_size, validation_split):
    """
    Prepare ImageDataGenerator for training and validation
    Note: ImageDataGenerator expects subdirectories to be class names
    So dataset_path should contain subdirectories for each class
    """
    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=30,
        zoom_range=0.2,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=validation_split
    )
    
    # Only rescaling for validation (no augmentation)
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=validation_split
    )
    
    # Training generator
    # ImageDataGenerator expects: dataset_path/class1/, dataset_path/class2/, etc.
    train_generator = train_datagen.flow_from_directory(
        dataset_path,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )
    
    # Validation generator
    val_generator = val_datagen.flow_from_directory(
        dataset_path,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )
    
    return train_generator, val_generator

def train_model():
    """
    Main training function
    """
    print("=" * 60)
    print("Tomato Disease Detection - Training from Scratch")
    print("=" * 60)
    
    # Check if dataset exists
    if not os.path.exists(DATASET_PATH):
        print(f"ERROR: Dataset directory '{DATASET_PATH}' not found!")
        print("Please ensure the dataset is organized as:")
        print("dataset/")
        print("  ├── Bacterial_spot/")
        print("  ├── Early_blight/")
        print("  ├── Late_blight/")
        print("  ├── Healthy/")
        print("  ├── Not_Tomato/")
        print("  └── ...")
        print("\nNote: Each class should be a subdirectory directly under 'dataset/'")
        print("ImageDataGenerator expects this structure for automatic class detection.")
        return
    
    # Get class names
    class_names = get_class_names(DATASET_PATH)
    num_classes = len(class_names)
    
    print(f"\nFound {num_classes} classes:")
    for i, cls in enumerate(class_names):
        print(f"  {i+1}. {cls}")
    
    if num_classes == 0:
        print("ERROR: No classes found in dataset!")
        return
    
    # Prepare data generators
    print("\nPreparing data generators...")
    train_gen, val_gen = prepare_data_generators(
        DATASET_PATH, IMG_SIZE, BATCH_SIZE, VALIDATION_SPLIT
    )
    
    print(f"Training samples: {train_gen.samples}")
    print(f"Validation samples: {val_gen.samples}")
    
    # Create model
    print("\nCreating custom CNN architecture...")
    model = create_custom_cnn(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=num_classes)
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("\nModel Architecture:")
    model.summary()
    
    # Callbacks
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ModelCheckpoint(
            MODEL_PATH,
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    # Train model
    print("\nStarting training...")
    print("=" * 60)
    
    history = model.fit(
        train_gen,
        epochs=EPOCHS,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    model.save(MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")
    
    # Save class names
    with open("class_names.txt", "w") as f:
        for cls in class_names:
            f.write(f"{cls}\n")
    print("Class names saved to class_names.txt")
    
    # Plot training history
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    print("Training history saved to training_history.png")
    
    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print("=" * 60)

if __name__ == "__main__":
    train_model()

