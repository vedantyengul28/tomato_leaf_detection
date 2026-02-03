"""
Tomato Leaf & Fruit Disease Detection - Single Image Testing Script
Tests a single image with the inference logic
"""

import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing import image
import cv2

# Configuration
MODEL_PATH = "tomato_model.h5"
IMG_SIZE = 224
CONFIDENCE_THRESHOLD = 0.60

def load_class_names():
    """
    Load class names from file
    """
    if not os.path.exists("class_names.txt"):
        print("ERROR: class_names.txt not found!")
        print("Please train the model first using train.py")
        return None
    
    with open("class_names.txt", "r") as f:
        class_names = [line.strip() for line in f.readlines()]
    
    return class_names

def preprocess_image(img_path):
    """
    Preprocess image for prediction
    """
    # Load image
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0  # Normalize
    
    return img_array

def predict_image(model, img_path, class_names):
    """
    Predict disease from image with inference logic
    """
    # Preprocess image
    img_array = preprocess_image(img_path)
    
    # Predict
    predictions = model.predict(img_array, verbose=0)
    predicted_class_idx = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class_idx]
    predicted_class = class_names[predicted_class_idx]
    
    # Apply inference logic
    if predicted_class == "Not_Tomato" or confidence < CONFIDENCE_THRESHOLD:
        result = "This is NOT a tomato leaf or tomato fruit"
        is_tomato = False
    else:
        result = f"Tomato disease detected: {predicted_class}"
        is_tomato = True
    
    return {
        'predicted_class': predicted_class,
        'confidence': float(confidence),
        'result': result,
        'is_tomato': is_tomato,
        'all_predictions': {class_names[i]: float(predictions[0][i]) for i in range(len(class_names))}
    }

def main():
    """
    Main function for testing
    """
    if len(sys.argv) < 2:
        print("Usage: python test.py <image_path>")
        print("Example: python test.py test_image.jpg")
        sys.exit(1)
    
    img_path = sys.argv[1]
    
    # Check if image exists
    if not os.path.exists(img_path):
        print(f"ERROR: Image file '{img_path}' not found!")
        sys.exit(1)
    
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model file '{MODEL_PATH}' not found!")
        print("Please train the model first using train.py")
        sys.exit(1)
    
    # Load class names
    class_names = load_class_names()
    if class_names is None:
        sys.exit(1)
    
    # Load model
    print(f"Loading model from {MODEL_PATH}...")
    model = keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully!")
    
    # Predict
    print(f"\nAnalyzing image: {img_path}")
    print("=" * 60)
    
    result = predict_image(model, img_path, class_names)
    
    # Display results
    print(f"\nPredicted Class: {result['predicted_class']}")
    print(f"Confidence: {result['confidence']:.4f} ({result['confidence']*100:.2f}%)")
    print(f"\nResult: {result['result']}")
    
    print("\n" + "=" * 60)
    print("Top 3 Predictions:")
    print("-" * 60)
    
    # Sort predictions by confidence
    sorted_predictions = sorted(
        result['all_predictions'].items(),
        key=lambda x: x[1],
        reverse=True
    )
    
    for i, (class_name, conf) in enumerate(sorted_predictions[:3], 1):
        print(f"{i}. {class_name}: {conf:.4f} ({conf*100:.2f}%)")
    
    print("=" * 60)

if __name__ == "__main__":
    main()


