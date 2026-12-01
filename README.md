# Traffic Sign Detection and Recognition

## 1. Project Overview

Traffic Sign Detection and Recognition is a university project focused on detecting and recognizing traffic signs from images using deep learning and the YOLO object detection framework.

The system aims to identify traffic signs in input images, locate them using bounding boxes, and predict their corresponding classes.

The project uses a custom YOLO-format dataset containing 10 traffic sign classes, divided into training, validation, and testing subsets.

## 2. Project Objectives

The main objectives are:

- Develop an image-based traffic sign detection system.
- Use the Ultralytics YOLO framework for object detection.
- Detect traffic signs and locate them using bounding boxes.
- Recognize traffic signs using the trained class predictions.
- Evaluate the model using standard object detection metrics.
- Support CPU-based training and inference.
- Build a modular, maintainable Python project.

## 3. Project Scope

### Included

- Image-based traffic sign detection.
- Recognition of 10 traffic sign classes.
- YOLO-based object detection.
- Image preprocessing and inference.
- Model evaluation.
- Annotated image output.
- Testing and documentation.

### Not Included

- Real-time webcam detection.
- Video processing.
- Web application development.
- Unnecessary GUI functionality.

## 4. Technology Stack

| Technology       | Purpose                    |
| ---------------- | -------------------------- |
| Python 3.12      | Main programming language  |
| Ultralytics YOLO | Object detection framework |
| PyTorch          | Deep learning framework    |
| Torchvision      | Vision-related operations  |
| OpenCV           | Image processing           |
| PyYAML           | YAML configuration         |
| Git and GitHub   | Version control            |

The project is configured to support CPU-based execution on systems without an NVIDIA GPU.

## 5. Dataset Information

The project uses a custom traffic sign dataset in YOLO object detection format.

Dataset splits:

- Training: `train`
- Validation: `valid`
- Testing: `test`

Dataset directory:

`data/processed/traffic-sign-yolo/`

### Traffic Sign Classes

| Class ID | Class Name                       |
| -------- | -------------------------------- |
| 0        | Stop                             |
| 1        | School                           |
| 2        | Speed_limit_50                   |
| 3        | Keep_right                       |
| 4        | Keep_left                        |
| 5        | Added_lane_from_entering_roadway |
| 6        | Bicycles_and_pedestrians         |
| 7        | Cross_roads                      |
| 8        | Flagger_present                  |
| 9        | Gusty_winds_area                 |

Total classes: **10**

Dataset configuration is maintained in `data.yaml`.

## 6. Project Structure

```text
Traffic-Sign-Detection/
│
├── main.py
├── requirements.txt
├── README.md
│
├── config/
├── data/
├── models/
├── outputs/
│
├── src/
│   ├── detection/
│   ├── recognition/
│   └── utils/
│
├── tests/
│
└── .venv/
```

## 7. Environment Setup

### Requirements

- Windows 10 or compatible operating system.
- Python 3.12.
- Git.
- Virtual environment.
- CPU-compatible PyTorch installation.

### Create and activate virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Upgrade pip

```powershell
python -m pip install --upgrade pip
```

### Install CPU-only PyTorch

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### Install project dependencies

```powershell
python -m pip install -r requirements.txt
```

## 8. Dependency Verification

Check the installed dependencies:

```powershell
python -m pip check
```

Verify the libraries and CPU availability:

```powershell
python -c "import torch, torchvision, ultralytics, cv2, yaml; print('PyTorch:', torch.__version__); print('Torchvision:', torchvision.__version__); print('Ultralytics:', ultralytics.__version__); print('OpenCV:', cv2.__version__); print('PyYAML:', yaml.__version__); print('CUDA Available:', torch.cuda.is_available())"
```

## 9. Model and Training Status

The environment has been configured successfully.

The YOLO11n pretrained model has been successfully initialized on CPU to verify model loading.

Model training and project-specific inference are planned for subsequent development phases.

## 10. Development Roadmap

1. Project foundation and dataset validation.
2. YOLO model preparation and training.
3. Model evaluation.
4. Traffic sign detection.
5. Recognition results and output processing.
6. Testing and debugging.
7. Final documentation and GitHub organization.
8. University submission preparation.

## 11. Current Project Status

**Current phase:** Project Foundation and Dataset Validation.

**Environment:** Successfully configured.

**YOLO initialization:** Successful.

**Execution device:** CPU.

**Model training:** Not started.

---

## 12. License

This project is maintained under the MIT License.

See the `LICENSE` file for details, subject to the repository's existing license file.
