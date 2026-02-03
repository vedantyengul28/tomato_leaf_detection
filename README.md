# Tomato Leaf & Fruit Disease Detection System

A complete, production-ready machine learning system for detecting tomato leaf and fruit diseases. This system is trained from scratch (no pretrained models) and includes a Flask web portal for predictions and a Raspberry Pi deployment option for real-time camera inference.

## 🎯 Project Overview

This system can:
- Detect multiple tomato leaf diseases (Bacterial spot, Early blight, Late blight, Leaf mold, etc.)
- Detect tomato fruit diseases
- Reject non-tomato objects (leaves, fruits, backgrounds)
- Provide real-time predictions via web portal
- Deploy on Raspberry Pi with camera input
- Store prediction history in a database

## 📋 Table of Contents

- [Features](#features)
- [Dataset Setup](#dataset-setup)
- [Installation](#installation)
- [Training the Model](#training-the-model)
- [Testing](#testing)
- [Flask Web Application](#flask-web-application)
- [Raspberry Pi Deployment](#raspberry-pi-deployment)
- [Project Structure](#project-structure)
- [Inference Logic](#inference-logic)
- [Troubleshooting](#troubleshooting)

## ✨ Features

- **Custom CNN Architecture**: Trained from scratch (no pretrained models)
- **Multi-Class Classification**: Detects 10+ tomato diseases + rejection class
- **Non-Tomato Rejection**: Automatically rejects non-tomato objects
- **Web Portal**: Flask-based admin interface with login
- **Prediction History**: SQLite database stores all predictions
- **Raspberry Pi Compatible**: TensorFlow Lite model for edge deployment
- **Real-Time Camera Inference**: Live detection using camera input

## 📁 Dataset Setup

### Dataset Structure

**Option 1: Nested Structure (Original Dataset Format)**

If you download the dataset from Mendeley, it may come in this nested structure:

```
dataset/
├── Tomato_leaf_disease/
│   ├── Bacterial_spot/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   ├── Early_blight/
│   ├── Late_blight/
│   ├── Leaf_mold/
│   ├── Septoria_leaf_spot/
│   ├── Spider_mites/
│   ├── Target_spot/
│   ├── Yellow_leaf_curl_virus/
│   ├── Mosaic_virus/
│   └── Healthy/
└── Not_Tomato/
    ├── Leaves/
    │   ├── apple_leaf1.jpg
    │   ├── potato_leaf1.jpg
    │   └── ...
    ├── Fruits/
    │   ├── banana1.jpg
    │   ├── apple1.jpg
    │   └── ...
    └── Backgrounds/
        ├── soil1.jpg
        ├── sky1.jpg
        └── ...
```

**If you have nested structure, run the preparation script:**

```bash
python prepare_dataset.py
```

This will create `dataset_organized/` with the flat structure required for training.

**Option 2: Flat Structure (Required for Training)**

For training, the dataset must be organized as:

```
dataset_organized/  (or dataset/)
├── Bacterial_spot/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── Early_blight/
├── Late_blight/
├── Leaf_mold/
├── Septoria_leaf_spot/
├── Spider_mites/
├── Target_spot/
├── Yellow_leaf_curl_virus/
├── Mosaic_virus/
├── Healthy/
└── Not_Tomato/
    ├── image1.jpg
    ├── image2.jpg
    └── ...
```

**Note**: Each class must be a direct subdirectory under the dataset folder. This is required by Keras ImageDataGenerator.

### Downloading the Dataset

1. **Tomato Leaf Disease Dataset**:
   - Link: https://data.mendeley.com/datasets/93h9p62kg4/1
   - Download and extract the dataset
   - Organize into the structure above

2. **Not_Tomato Dataset**:
   - Create a `Not_Tomato` folder
   - Add images of:
     - Other plant leaves (apple, potato, corn, etc.)
     - Other fruits (banana, apple, mango, orange, etc.)
     - Random backgrounds (soil, sky, farm scenes, objects)

## 🔧 Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Step 1: Clone or Download the Project

```bash
cd tomato_project
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

**Note for Raspberry Pi**: You may need to install TensorFlow Lite Runtime separately:

```bash
pip install tflite-runtime
```

## 🚀 Training the Model

### Step 1: Prepare Dataset

**If your dataset has nested structure** (Tomato_leaf_disease/ subfolder), run:

```bash
python prepare_dataset.py
```

This will reorganize your dataset into the flat structure required for training.

**If your dataset already has flat structure**, you can skip this step.

### Step 2: Train the Model

```bash
python train.py
```

**Training Configuration**:
- Input size: 224 x 224 x 3
- Batch size: 32
- Epochs: 50 (with early stopping)
- Validation split: 20%
- Optimizer: Adam
- Loss: Categorical crossentropy

**Training Features**:
- Data augmentation (rotation, zoom, flip)
- Early stopping to prevent overfitting
- Model checkpointing (saves best model)
- Learning rate reduction on plateau
- Training history visualization

**Output Files**:
- `tomato_model.h5` - Trained Keras model
- `class_names.txt` - List of class names
- `training_history.png` - Training curves

### Training Time

Training time depends on:
- Dataset size
- Hardware (CPU/GPU)
- Number of epochs

On a modern GPU, training typically takes 1-3 hours for a medium-sized dataset.

## 🧪 Testing

### Single Image Testing

Test a single image using the command line:

```bash
python test.py path/to/image.jpg
```

**Example**:
```bash
python test.py test_images/tomato_leaf.jpg
```

**Output**:
- Predicted class
- Confidence score
- Final result (with inference logic applied)
- Top 3 predictions

### Inference Logic

The system applies the following logic:

```
IF predicted_class == "Not_Tomato" OR confidence < 0.60:
    OUTPUT → "This is NOT a tomato leaf or tomato fruit"
ELSE:
    OUTPUT → "Tomato disease detected: <disease_name>"
```

## 🌐 Flask Web Application

### Starting the Web Server

```bash
python app.py
```

The application will start on `http://localhost:5000`

### Default Login Credentials

- **Username**: `admin`
- **Password**: `admin123`

**⚠️ Important**: Change the default password in production!

### Web Portal Features

1. **Dashboard**:
   - Statistics (total predictions, tomato detections, rejections)
   - Recent predictions
   - Quick actions

2. **Upload Image**:
   - Drag-and-drop or click to upload
   - Supported formats: PNG, JPG, JPEG, GIF, BMP
   - Max file size: 16MB

3. **Prediction Results**:
   - Image preview
   - Detection result
   - Confidence score
   - Detailed predictions for all classes

4. **Prediction History**:
   - View all past predictions
   - Paginated results
   - Filter by date/time

### Database

The application uses SQLite database (`database.db`) to store:
- User accounts
- Prediction history (image path, class, confidence, timestamp)

## 🍓 Raspberry Pi Deployment

### Step 1: Convert Model to TensorFlow Lite

On your development machine:

```bash
python convert_tflite.py
```

This creates `tomato_model.tflite` - a lightweight model optimized for edge devices.

### Step 2: Transfer Files to Raspberry Pi

Transfer the following files to your Raspberry Pi:
- `tomato_model.tflite`
- `class_names.txt`
- `pi_camera_infer.py`

### Step 3: Install Dependencies on Raspberry Pi

```bash
pip install opencv-python pillow numpy tflite-runtime
```

### Step 4: Run Camera Inference

```bash
python pi_camera_infer.py
```

**Features**:
- Real-time camera feed
- Live predictions
- Confidence scores
- Press 'q' to quit

**Camera Configuration**:
- Default camera index: 0
- Modify `CAMERA_INDEX` in `pi_camera_infer.py` if needed

### Raspberry Pi Requirements

- Raspberry Pi 3B+ or higher (recommended: Pi 4)
- Camera module (USB or Raspberry Pi Camera)
- Python 3.8+
- At least 2GB RAM

## 📂 Project Structure

```
tomato_project/
├── dataset/                      # Dataset directory (create this)
│   ├── Tomato_leaf_disease/
│   └── Not_Tomato/
├── dataset_organized/             # Reorganized dataset (after prepare_dataset.py)
│   ├── Bacterial_spot/
│   ├── Early_blight/
│   ├── Not_Tomato/
│   └── ...
├── templates/                    # Flask HTML templates
│   ├── login.html
│   ├── dashboard.html
│   ├── upload.html
│   ├── results.html
│   └── history.html
├── static/
│   └── uploads/                  # Uploaded images
├── prepare_dataset.py             # Dataset reorganization script
├── train.py                      # Model training script
├── test.py                       # Single image testing
├── convert_tflite.py             # TFLite conversion
├── pi_camera_infer.py            # Raspberry Pi inference
├── app.py                        # Flask web application
├── models.py                     # Database models
├── requirements.txt              # Python dependencies
├── README.md                     # This file
├── tomato_model.h5               # Trained model (after training)
├── tomato_model.tflite           # TFLite model (after conversion)
├── class_names.txt               # Class names (after training)
├── database.db                   # SQLite database (created automatically)
└── training_history.png          # Training curves (after training)
```

## 🔍 Inference Logic Explained

The system uses a two-stage inference logic:

1. **Model Prediction**: The CNN predicts a class and confidence score
2. **Logic Application**:
   - If class is "Not_Tomato" → Reject
   - If confidence < 60% → Reject (low confidence)
   - Otherwise → Accept and display disease name

This ensures:
- High accuracy for tomato detection
- Automatic rejection of non-tomato objects
- Confidence-based filtering

## 🐛 Troubleshooting

### Training Issues

**Problem**: "Dataset directory not found"
- **Solution**: Ensure `dataset/` folder exists with proper structure

**Problem**: "Out of memory" during training
- **Solution**: Reduce `BATCH_SIZE` in `train.py` (try 16 or 8)

**Problem**: Training is very slow
- **Solution**: Use GPU if available, or reduce image size/epochs

### Flask Application Issues

**Problem**: "Model not loaded"
- **Solution**: Ensure `tomato_model.h5` exists in project root

**Problem**: "Database error"
- **Solution**: Delete `database.db` and restart the app (it will recreate)

**Problem**: Images not displaying
- **Solution**: Check `static/uploads/` directory exists and has write permissions

### Raspberry Pi Issues

**Problem**: "Camera not found"
- **Solution**: Check camera connection, try different `CAMERA_INDEX` values

**Problem**: "TFLite model not found"
- **Solution**: Run `convert_tflite.py` first to create the TFLite model

**Problem**: Slow inference on Pi
- **Solution**: This is normal. Consider using a Pi 4 with more RAM

## 📊 Model Architecture

The custom CNN architecture includes:

- **5 Convolutional Blocks**: Progressive feature extraction
- **Batch Normalization**: Stabilizes training
- **Dropout Layers**: Prevents overfitting
- **Dense Layers**: Final classification
- **Total Parameters**: ~15-20 million (lightweight for edge deployment)

## 🎓 Use Cases

- **Farm Monitoring**: Automated disease detection in fields
- **Factory Quality Control**: Sorting healthy vs. diseased tomatoes
- **Research**: Disease classification and analysis
- **Education**: Machine learning project demonstration

## 📝 Notes

- The model is trained **from scratch** (no pretrained weights)
- All images are resized to 224x224 pixels
- Images are normalized to [0, 1] range
- The system requires at least 60% confidence for tomato detection
- "Not_Tomato" class is mandatory for rejection functionality

## 🔐 Security Notes

- Change default admin password in production
- Use environment variables for sensitive configuration
- Consider adding HTTPS for production deployment
- Implement proper user authentication for multi-user scenarios

## 📄 License

This project is provided as-is for educational and research purposes.

## 🤝 Contributing

This is a complete project template. Feel free to:
- Modify the CNN architecture
- Add new disease classes
- Improve the web interface
- Optimize for specific hardware

## 📧 Support

For issues or questions:
1. Check the [Troubleshooting](#troubleshooting) section
2. Review the code comments
3. Ensure all dependencies are installed correctly

---

**Built with**: TensorFlow, Keras, Flask, OpenCV

**Designed for**: Production deployment in farms, factories, and research facilities

