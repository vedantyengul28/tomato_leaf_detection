"""
Convert trained Keras model to TensorFlow Lite format for Raspberry Pi
"""

import os
import tensorflow as tf
from tensorflow import keras

MODEL_PATH = "tomato_model.h5"
TFLITE_MODEL_PATH = "tomato_model.tflite"

def convert_to_tflite():
    """
    Convert Keras model to TensorFlow Lite format
    """
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model file '{MODEL_PATH}' not found!")
        print("Please train the model first using train.py")
        return
    
    print(f"Loading model from {MODEL_PATH}...")
    model = keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully!")
    
    print("\nConverting to TensorFlow Lite format...")
    
    # Convert to TFLite
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    # Optimize for size and speed (optional optimizations)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    # Convert
    tflite_model = converter.convert()
    
    # Save TFLite model
    with open(TFLITE_MODEL_PATH, 'wb') as f:
        f.write(tflite_model)
    
    print(f"TensorFlow Lite model saved to {TFLITE_MODEL_PATH}")
    
    # Get model size
    model_size = os.path.getsize(TFLITE_MODEL_PATH) / (1024 * 1024)  # MB
    print(f"Model size: {model_size:.2f} MB")
    
    print("\nConversion completed successfully!")
    print("The model is now ready for Raspberry Pi deployment.")

if __name__ == "__main__":
    convert_to_tflite()


