"""
Raspberry Pi Camera Inference Script
Real-time disease detection using camera input
"""

import os
import numpy as np
import cv2
from PIL import Image

# Try to import tflite_runtime, fallback to tensorflow.lite
try:
    import tflite_runtime.interpreter as tflite
except ImportError:
    try:
        from tensorflow import lite as tflite
    except ImportError:
        print("ERROR: Neither tflite_runtime nor tensorflow.lite is available!")
        print("Please install: pip install tflite-runtime")
        print("Or: pip install tensorflow")
        exit(1)

# Configuration
TFLITE_MODEL_PATH = "tomato_model.tflite"
IMG_SIZE = 224
CONFIDENCE_THRESHOLD = 0.60
CAMERA_INDEX = 0  # Usually 0 for default camera

def load_class_names():
    """
    Load class names from file
    """
    if not os.path.exists("class_names.txt"):
        print("ERROR: class_names.txt not found!")
        return None
    
    with open("class_names.txt", "r") as f:
        class_names = [line.strip() for line in f.readlines()]
    
    return class_names

def preprocess_frame(frame):
    """
    Preprocess camera frame for prediction
    """
    # Resize frame
    resized = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    
    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    
    # Normalize
    normalized = rgb_frame.astype(np.float32) / 255.0
    
    # Expand dimensions for batch
    input_data = np.expand_dims(normalized, axis=0)
    
    return input_data

def predict_frame(interpreter, input_data, class_names):
    """
    Predict disease from frame with inference logic
    """
    # Get input and output tensors
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # Set input tensor
    interpreter.set_tensor(input_details[0]['index'], input_data)
    
    # Run inference
    interpreter.invoke()
    
    # Get predictions
    predictions = interpreter.get_tensor(output_details[0]['index'])[0]
    
    # Get predicted class
    predicted_class_idx = np.argmax(predictions)
    confidence = predictions[predicted_class_idx]
    predicted_class = class_names[predicted_class_idx]
    
    # Apply inference logic
    if predicted_class == "Not_Tomato" or confidence < CONFIDENCE_THRESHOLD:
        result = "NOT a tomato"
        is_tomato = False
    else:
        result = f"{predicted_class}"
        is_tomato = True
    
    return {
        'predicted_class': predicted_class,
        'confidence': float(confidence),
        'result': result,
        'is_tomato': is_tomato
    }

def main():
    """
    Main function for real-time camera inference
    """
    # Check if TFLite model exists
    if not os.path.exists(TFLITE_MODEL_PATH):
        print(f"ERROR: TFLite model file '{TFLITE_MODEL_PATH}' not found!")
        print("Please convert the model first using convert_tflite.py")
        return
    
    # Load class names
    class_names = load_class_names()
    if class_names is None:
        return
    
    # Load TFLite model
    print(f"Loading TFLite model from {TFLITE_MODEL_PATH}...")
    interpreter = tflite.Interpreter(model_path=TFLITE_MODEL_PATH)
    interpreter.allocate_tensors()
    print("Model loaded successfully!")
    
    # Initialize camera
    print(f"Initializing camera (index {CAMERA_INDEX})...")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    
    if not cap.isOpened():
        print(f"ERROR: Could not open camera {CAMERA_INDEX}")
        return
    
    print("Camera initialized. Press 'q' to quit.")
    print("=" * 60)
    
    try:
        while True:
            # Capture frame
            ret, frame = cap.read()
            if not ret:
                print("ERROR: Failed to capture frame")
                break
            
            # Preprocess frame
            input_data = preprocess_frame(frame)
            
            # Predict
            result = predict_frame(interpreter, input_data, class_names)
            
            # Display results on frame
            display_frame = frame.copy()
            
            # Background for text
            cv2.rectangle(display_frame, (10, 10), (500, 100), (0, 0, 0), -1)
            
            # Prediction text
            if result['is_tomato']:
                color = (0, 255, 0)  # Green for tomato
                text = f"Tomato: {result['result']}"
            else:
                color = (0, 0, 255)  # Red for not tomato
                text = result['result']
            
            cv2.putText(display_frame, text, (20, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            
            # Confidence text
            conf_text = f"Confidence: {result['confidence']*100:.1f}%"
            cv2.putText(display_frame, conf_text, (20, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Display frame
            cv2.imshow('Tomato Disease Detection', display_frame)
            
            # Print to console
            print(f"\rPrediction: {result['result']} | Confidence: {result['confidence']*100:.1f}%", end='', flush=True)
            
            # Press 'q' to quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    
    finally:
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print("\nCamera released. Exiting...")

if __name__ == "__main__":
    main()

