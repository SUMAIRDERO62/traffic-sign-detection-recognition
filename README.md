# 🚦 Traffic Sign Detection and Recognition

**Group 05 | BS Artificial Intelligence | Computer Vision Project**

An image-based traffic sign detection and recognition system powered by **YOLO11n**, Ultralytics, PyTorch, OpenCV, and Streamlit.

The system detects supported traffic signs in uploaded images, identifies their classes, draws bounding boxes, displays confidence scores, and saves annotated results.

---

## 📌 Table of Contents

1. Project Overview
2. Objectives
3. Key Features
4. Technology Stack
5. Dataset Information
6. Traffic Sign Classes
7. Model Architecture
8. Project Structure
9. Installation and Setup
10. Running the Application
11. Command-Line Detection
12. Model Training
13. Model Evaluation
14. Performance Results
15. Output Examples
16. Limitations
17. Future Improvements
18. Troubleshooting
19. License

---

## 1. Project Overview

Traffic Sign Detection and Recognition is a computer vision project developed to identify and locate traffic signs in digital images using deep learning.

The project uses the YOLO11n object detection model, trained on a custom dataset containing 10 traffic sign classes.

For an input image, the system:

- Detects traffic signs.
- Predicts the corresponding class.
- Calculates detection confidence.
- Draws bounding boxes around detected signs.
- Displays detection information.
- Saves the annotated image.

A Streamlit web interface provides an easy way to upload images and visualize detection results.

**Input:** Single image  
**Output:** Annotated image with detected traffic signs, class labels, and confidence scores.

> This project currently supports image-based detection only. Webcam and video processing are not implemented.

---

## 2. Project Objectives

- Develop a deep-learning-based traffic sign detection system.
- Train a YOLO11n model on a custom traffic sign dataset.
- Recognize 10 supported traffic sign classes.
- Locate detected signs using bounding boxes.
- Evaluate the model using standard object detection metrics.
- Support CPU-based local inference.
- Develop a user-friendly Streamlit demonstration interface.
- Save and download annotated prediction images.

---

## 3. Key Features

| Feature            | Description                               |
| ------------------ | ----------------------------------------- |
| Object Detection   | YOLO11n-based traffic sign detection      |
| Recognition        | Prediction across 10 traffic sign classes |
| Bounding Boxes     | Visual localization of detected signs     |
| Confidence Scores  | Confidence percentage for each detection  |
| Image Upload       | Upload JPG, JPEG, PNG, BMP, WEBP, or TIFF |
| Confidence Control | Adjustable detection threshold            |
| Annotated Output   | Save processed images                     |
| Download           | Download the annotated result             |
| Evaluation         | Precision, recall, mAP50, mAP50-95        |
| Visualization      | Confusion matrices and evaluation curves  |
| Web Interface      | Streamlit-based local application         |

---

## 4. Technology Stack

| Technology     | Purpose                     |
| -------------- | --------------------------- |
| Python 3.12    | Main programming language   |
| YOLO11n        | Object detection model      |
| Ultralytics    | YOLO framework              |
| PyTorch        | Deep learning framework     |
| Torchvision    | Computer vision operations  |
| OpenCV         | Image processing            |
| NumPy          | Numerical operations        |
| PyYAML         | Dataset configuration       |
| Streamlit      | Web demonstration interface |
| Git and GitHub | Version control             |

---

## 5. Dataset Information

The project uses a custom dataset in YOLO object detection format.

**Dataset location:**

`data/processed/traffic-sign-yolo/`

### Dataset distribution

| Split      |  Images |
| ---------- | ------: |
| Training   |     363 |
| Validation |      83 |
| Testing    |      78 |
| **Total**  | **524** |

The dataset contains:

- 524 images.
- 524 corresponding label files.
- 10 traffic sign classes.
- 614 object annotations.
- YOLO-format bounding box annotations.

All images and annotations were validated during dataset preparation.

### Dataset structure

```text
traffic-sign-yolo/
├── train/
│   ├── images/
│   └── labels/
│
├── valid/
│   ├── images/
│   └── labels/
│
├── test/
│   ├── images/
│   └── labels/
│
└── data.yaml
```

### Traffic Sign Classes

| Class ID | Class Name                       |
| -------: | -------------------------------- |
|        0 | Stop                             |
|        1 | School                           |
|        2 | Speed_limit_50                   |
|        3 | Keep_right                       |
|        4 | Keep_left                        |
|        5 | Added_lane_from_entering_roadway |
|        6 | Bicycles_and_pedestrians         |
|        7 | Cross_roads                      |
|        8 | Flagger_present                  |
|        9 | Gusty_winds_area                 |

---

## 6. Model Architecture

The project uses **YOLO11n (You Only Look Once 11 Nano)** for object detection.

YOLO is a one-stage object detection architecture that predicts object locations and classes in a single inference process.

### Why YOLO11n?

- Lightweight model architecture.
- Suitable for image-based object detection.
- Relatively fast inference.
- Supports custom dataset training.
- Practical for CPU-based demonstration.

### Training Configuration

| Parameter          | Value                     |
| ------------------ | ------------------------- |
| Model              | YOLO11n                   |
| Pretrained weights | yolo11n.pt                |
| Task               | Object Detection          |
| Input Image Size   | 640 × 640                 |
| Epochs             | 30                        |
| Batch              | Automatic GPU selection   |
| Training Device    | Google Colab Tesla T4 GPU |
| Local Inference    | CPU                       |
| Number of Classes  | 10                        |

Transfer learning was used by initializing the model with pretrained YOLO11n weights and adapting it to the project's 10 traffic sign classes.

The best trained model was saved as:

`models/best.pt`

---

## 7. Project Structure

```text
Traffic-Sign-Detection/
│
├── app.py
├── main.py
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
│
├── config/
│
├── data/
│   └── processed/
│       └── traffic-sign-yolo/
│           ├── train/
│           ├── valid/
│           ├── test/
│           └── data.yaml
│
├── models/
│   └── best.pt
│
├── src/
│   ├── detector.py
│   └── evaluate.py
│
├── outputs/
│   └── predictions/
│
├── runs/
│   └── evaluation/
│       └── test_set/
│
└── .venv/
```

_Note: Some generated folders and files are created during training, evaluation, and inference. The dataset, model weights, virtual environment, and generated outputs may be excluded from GitHub through `.gitignore`._

---

## 8. Installation and Setup

### Prerequisites

- Windows 10 or later.
- Python 3.12.
- Git.
- Internet connection for dependency installation.
- Sufficient RAM and storage.
- CPU-compatible PyTorch installation.

### Step 1: Clone the repository

```powershell
git clone https://github.com/SUMAIRDERO62/traffic-sign-detection-recognition.git

cd traffic-sign-detection-recognition
```

### Step 2: Create a virtual environment

```powershell
python -m venv .venv
```

### Step 3: Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 4: Upgrade pip

```powershell
python -m pip install --upgrade pip
```

### Step 5: Install PyTorch

For CPU-based execution:

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### Step 6: Install project dependencies

```powershell
python -m pip install -r requirements.txt
```

Install Streamlit if it is not already included:

```powershell
python -m pip install streamlit
```

### Step 7: Verify dependencies

```powershell
python -m pip check
```

Verify the important libraries:

```powershell
python -c "import torch, torchvision, ultralytics, cv2, yaml, streamlit; print('PyTorch:', torch.__version__); print('Torchvision:', torchvision.__version__); print('Ultralytics:', ultralytics.__version__); print('OpenCV:', cv2.__version__); print('CUDA Available:', torch.cuda.is_available()); print('Streamlit:', streamlit.__version__)"
```

---

## 9. Running the Application

The project provides a Streamlit interface for image-based traffic sign detection.

### Step 1: Ensure the trained model exists

```text
models/best.pt
```

The trained model weights must be available locally before running detection.

### Step 2: Start the Streamlit application

From the project root:

```powershell
python -m streamlit run app.py --browser.gatherUsageStats false
```

### Step 3: Open the application

Open the following address in your browser:

`http://localhost:8501`

### Step 4: Detect traffic signs

1. Upload a traffic sign image.
2. Adjust the confidence threshold if required.
3. Click **Detect Traffic Signs**.
4. View the original image.
5. View the annotated prediction.
6. Review detected class names and confidence scores.
7. Check bounding box coordinates.
8. Download the annotated image.

### Streamlit Interface Features

- Model loading status.
- CPU device information.
- Adjustable confidence threshold.
- Image upload.
- Original and annotated image comparison.
- Detection summary.
- Class ID and class name.
- Confidence percentage.
- Bounding box coordinates.
- Annotated image download.
- Saved prediction output.

### Stop the application

Press:

```text
Ctrl + C
```

in the terminal running Streamlit.

---

## 10. Command-Line Detection

The project also supports image inference through `main.py`.

From the project root, execute:

```powershell
python main.py --help
```

Run detection on an image:

```powershell
python main.py "path\to\your\image.jpg"
```

Set a custom confidence threshold:

```powershell
python main.py "path\to\your\image.jpg" --conf 0.35
```

The program loads the trained model, processes the input image, displays detection information, and saves the annotated result under:

`outputs/predictions/`

---

## 11. Model Training

Model training was performed using Google Colab with a Tesla T4 GPU.

### Training workflow

1. Prepare the YOLO-format dataset.
2. Upload the dataset to Google Colab.
3. Verify GPU availability.
4. Initialize pretrained YOLO11n weights.
5. Configure the dataset using `data.yaml`.
6. Train for 30 epochs.
7. Validate the model.
8. Save the best model weights.
9. Download `best.pt`.
10. Place the trained weights in the local `models/` directory.

### Training hardware

| Component       | Configuration          |
| --------------- | ---------------------- |
| Platform        | Google Colab           |
| GPU             | NVIDIA Tesla T4        |
| GPU Memory      | Approximately 14.56 GB |
| Training Epochs | 30                     |
| Image Size      | 640 × 640              |

Training was completed successfully, and the best trained weights were transferred to the local project.

_The training script and dataset are managed separately from the local inference application. Follow the actual training script and its configuration when reproducing training._

---

## 12. Model Evaluation

The trained model was evaluated using the independent test split.

Evaluation metrics:

- **Precision:** Measures how many predicted detections are correct.
- **Recall:** Measures how many actual objects were successfully detected.
- **mAP@50:** Mean Average Precision at IoU threshold 0.50.
- **mAP@50-95:** Mean Average Precision averaged across IoU thresholds from 0.50 to 0.95.

### Evaluation outputs

The evaluation process generated:

- Confusion matrix.
- Normalized confusion matrix.
- Precision curve.
- Recall curve.
- Precision-Recall curve.
- F1 curve.
- Per-class metrics.
- JSON metrics summary.
- Test-set prediction visualizations.

Evaluation results are stored under:

`runs/evaluation/test_set/`

---

## 13. Performance Results

### Independent Test Set Results

| Metric    |  Result |
| --------- | ------: |
| Precision |  99.03% |
| Recall    | 100.00% |
| mAP@50    | 100.00% |
| mAP@50-95 |  95.60% |

### Test Dataset

| Parameter              | Value |
| ---------------------- | ----: |
| Test Images            |    78 |
| Ground-truth Instances |    87 |
| Traffic Sign Classes   |    10 |

### Validation Results

The validation results obtained during training were:

| Metric    |  Result |
| --------- | ------: |
| Precision |  98.60% |
| Recall    |  98.80% |
| mAP@50    | 100.00% |
| mAP@50-95 |  96.60% |

**Important:** Validation metrics and independent test metrics are reported separately. They represent different dataset splits.

The reported results apply to this dataset and evaluation configuration; they should not be interpreted as a guarantee of perfect real-world performance.

---

## 14. Output Examples

After successful inference, annotated images are saved in:

`outputs/predictions/`

Each annotated result contains:

- Predicted traffic sign class.
- Confidence score.
- Bounding box around the detected object.

The Streamlit interface also provides a download option for the annotated image.

_Add genuine screenshots of the running application, original images, and prediction outputs here when preparing the final GitHub repository._

---

## 15. Limitations

- The current application supports single-image input only.
- Webcam and video detection are not implemented.
- The model recognizes only the 10 trained classes.
- Detection performance depends on image quality, lighting, object size, and visibility.
- Confidence threshold settings affect the number of detections.
- Dataset annotation quality can affect prediction performance.
- The test dataset is relatively small, so additional real-world testing is recommended.
- Local inference uses CPU and may be slower than GPU inference.

---

## 16. Future Improvements

Potential improvements include:

- Expanding the dataset with more traffic sign categories.
- Improving annotation quality and dataset diversity.
- Testing on larger real-world datasets.
- Optimizing inference speed.
- Adding webcam-based real-time detection.
- Supporting video processing.
- Deploying the application to a cloud platform.
- Improving model generalization under different lighting and weather conditions.

---

## 17. Troubleshooting

### Model weights not found

Verify that the trained model exists:

```powershell
Test-Path .\models\best.pt
```

If the result is `False`, place the trained weights in the `models` directory.

### Streamlit command not found

Use:

```powershell
python -m pip install streamlit
```

Run the application with:

```powershell
python -m streamlit run app.py
```

### Detection fails

Check:

- Virtual environment activation.
- Installed dependencies.
- Model file availability.
- Input image validity.
- Terminal error messages.

### Port 8501 is already in use

Stop the existing Streamlit process with `Ctrl + C`, or run:

```powershell
python -m streamlit run app.py --server.port 8502
```

Then open:

`http://localhost:8502`

---

## 18. Project Status

| Development Phase                  | Status      |
| ---------------------------------- | ----------- |
| Project Foundation                 | Complete    |
| Dataset Preparation and Validation | Complete    |
| YOLO11n Training                   | Complete    |
| Model Evaluation                   | Complete    |
| Detection and Recognition System   | Complete    |
| Command-Line Inference             | Complete    |
| Streamlit Demo Application         | Complete    |
| Image Inference Testing            | Complete    |
| Documentation and Final Submission | In Progress |

---

## 19. License

This project is maintained under the MIT License.

See the `LICENSE` file for license details.

---

## 👨‍💻 Project Information

**Project:** Traffic Sign Detection and Recognition  
**Group:** Group 05  
**Degree:** BS Artificial Intelligence  
**Domain:** Computer Vision and Deep Learning

**Developer Links:**

- [LinkedIn](https://www.linkedin.com/in/sumair-ahmed-dero-70ba852a0)
- [Portfolio](https://sumair-ahmed-dero-ai-journey.vercel.app/)

---

**Built as an academic computer vision project using YOLO11n, PyTorch, and Streamlit.**
