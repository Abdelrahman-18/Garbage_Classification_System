# ♻️ Garbage Classification System (EcoScan)

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.x-111827?style=flat-square&logo=python&logoColor=3776AB" alt="Python" />
  <img src="https://img.shields.io/badge/PyTorch-MobileNetV2-111827?style=flat-square&logo=pytorch&logoColor=EE4C2C" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Torchvision-Computer_Vision-111827?style=flat-square&logo=pytorch&logoColor=EE4C2C" alt="Torchvision" />
  <img src="https://img.shields.io/badge/Tkinter-Desktop_GUI-111827?style=flat-square" alt="Tkinter GUI" />
</p>

## 📌 Project Overview

Automated waste sorting is a high-impact computer vision application for smart recycling and environmental sustainability.  
This project implements an end-to-end **Deep Learning Garbage Classification System** built with **PyTorch** and **MobileNetV2 Transfer Learning**, paired with **EcoScan**—a standalone **Tkinter desktop GUI** that performs real-time waste image classification with per-class confidence bars.

The system:
- Preprocesses and augments multi-class waste imagery (resizing, random flips/rotations, ImageNet normalization)
- Fine-tunes a pretrained **MobileNetV2** backbone with a custom multi-layer classification head (`Dropout` → `Linear(128)` → `ReLU` → `Dropout` → `6 classes`)
- Evaluates model performance using held-out accuracy, precision/recall reports, and confusion matrices
- Exports trained weights to `garbage_model.pth`
- Deploys real-time inference via the **EcoScan** desktop application (`GUI.py`)

---

## 📋 Pipeline Summary

| Step | Stage | Description |
| :--- | :--- | :--- |
| **0** | Configuration | Define dataset paths, image resolution (`224×224`), and training hyperparameters |
| **1** | Data Loading | Load multi-class waste images using `torchvision.datasets` and `DataLoader` |
| **2** | Data Augmentation | Apply random horizontal/vertical transforms and ImageNet channel normalization |
| **3** | Dataset Split | Partition into Train, Validation, and Test splits |
| **4** | Model Architecture | Transfer learning with **MobileNetV2** + custom dropout/linear classifier head |
| **5** | Model Training | Optimize with Cross-Entropy Loss and Adam optimizer across epochs |
| **6** | Evaluation | Generate test accuracy, classification report, and confusion matrix |
| **7** | Weight Serialization | Save trained PyTorch state dictionary to `garbage_model.pth` |
| **8** | Desktop Deployment | Run `GUI.py` for interactive image upload and per-class probability bars |

---

## 🗂️ Supported Waste Categories

The model classifies images into **6 recycling categories**:
- `Cardboard`
- `Glass`
- `Metal`
- `Paper`
- `Plastic`
- `Trash`

---

## 🖼️ EcoScan Desktop GUI Preview

The included `GUI.py` application lets users load any local image (`JPG`, `PNG`, `BMP`), runs MobileNetV2 inference on CPU/GPU, highlights the top predicted category, and renders real-time probability progress bars across all 6 classes:

<p align="center">
  <img width="1126" height="912" alt="EcoScan Garbage Classifier GUI" src="https://github.com/user-attachments/assets/665920fb-4dd3-4ac9-bc9d-e10889e0b3c8" />
</p>

---

## 📂 Repository Structure

```text
Garbage_Classification_System/
├── Garbage_Classifier.ipynb   # End-to-end PyTorch training & evaluation notebook
├── GUI.py                     # EcoScan Tkinter desktop application for real-time inference
├── garbage_model.pth          # Trained MobileNetV2 model weights
├── requirements.txt           # Python dependencies
└── README.md
```

---

## ⚙️ Installation & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/Abdelrahman-18/Garbage_Classification_System.git
cd Garbage_Classification_System
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Launch the EcoScan Desktop GUI

```bash
python GUI.py
```

*(Or open `Garbage_Classifier.ipynb` in Jupyter Notebook to inspect and re-run the training pipeline.)*

---

## 🛠️ Technologies Used

- **Python 3**
- **PyTorch & Torchvision** (MobileNetV2 Transfer Learning)
- **Pillow (PIL)** (Image loading & transformations)
- **NumPy, Matplotlib & Seaborn**
- **Tkinter** (EcoScan Desktop GUI)
