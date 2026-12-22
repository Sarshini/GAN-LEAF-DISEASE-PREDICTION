# GAN-Sim-GAN: AI-Based Apple Leaf Disease Classification

A full-stack AI web application for classifying apple leaf diseases using deep learning and generative data augmentation.

## Project Overview

This project implements a DenseNet121-based classifier to identify three apple leaf diseases:
- **Scab** (Apple Scab)
- **Rust** (Apple Rust)
- **Healthy** (Healthy Apple Leaf)

The application is inspired by the IEEE research paper "GAN-Sim-GAN: Generative Data Augmentation for Apple Leaf Disease Classification."

## Technology Stack

### Machine Learning
- PyTorch
- Torchvision
- DenseNet121
- Grad-CAM
- OpenCV
- NumPy
- Scikit-learn

### Backend
- Python
- FastAPI
- Uvicorn
- Pydantic

### Frontend
- React.js
- Vite
- Tailwind CSS
- React Router DOM
- Axios
- Lucide React
- Recharts

## Dataset

**Source**: Kaggle Apple Leaf Disease Dataset by nirmalsankalana
**Identifier**: nirmalsankalana/apple-leaf-disease-dataset

### Dataset Statistics
- Healthy: 516 images
- Rust: 622 images
- Scab: 592 images
- Total: 1,730 images

## Project Structure

```
GAN-Sim-GAN/
├── frontend/          # React + Vite frontend
├── backend/           # FastAPI backend
├── ml-training/       # ML training scripts and models
│   ├── datasets/      # Dataset storage
│   ├── checkpoints/   # Model checkpoints
│   ├── reports/       # Training reports
│   ├── classification/# Classification scripts
│   ├── simulation/    # Simulation-based augmentation
│   ├── cyclegan/      # CycleGAN implementation
│   ├── scit/          # SCIT implementation
│   └── evaluation/    # Evaluation scripts
├── docs/              # Documentation
└── README.md
```

## Installation

### Python Environment Setup

```powershell
# Create virtual environment
python -m venv venv

# Activate virtual environment (Windows)
venv\Scripts\activate

# Install ML dependencies
pip install -r ml-training/requirements.txt
```

### Frontend Setup (requires Node.js)

```powershell
# Navigate to frontend
cd frontend

# Install dependencies
npm install

# Start development server
npm run dev
```

### Backend Setup

```powershell
# Navigate to backend
cd backend

# Install dependencies
pip install -r requirements.txt

# Start FastAPI server
uvicorn app.main:app --reload
```

## Development Phases

1. **Phase 0**: Project Planning and Environment Setup ✓
2. **Phase 1**: Dataset Download and Preparation
3. **Phase 2**: Baseline Deep Learning Model (DenseNet121)
4. **Phase 3**: Simulation-Based Data Augmentation
5. **Phase 4**: GAN-Based Generative Augmentation
6. **Phase 5**: Augmented Classifier Training
7. **Phase 6**: Explainable AI (Grad-CAM)
8. **Phase 7**: FastAPI Backend
9. **Phase 8**: React Frontend
10. **Phase 9**: Frontend-Backend Integration
11. **Phase 10**: Testing and QA
12. **Phase 11**: Deployment and Documentation

## Key Features

- Real-time apple leaf disease classification
- Grad-CAM visualization for model explainability
- Research-inspired data augmentation pipeline
- No permanent image storage (privacy-focused)
- Responsive web interface
- Model performance metrics display

## Research Methodology

This project implements two main tracks:

### Track A: Disease Classification
- DenseNet121-based classifier with transfer learning
- Stratified train/validation/test splits (70%/15%/15%)
- Traditional data augmentation (flips, rotations, color variations)

### Track B: Generative Data Augmentation
- Simulation-Based Data Augmentation (SDA)
- CycleGAN for cross-domain transformation
- SCIT-style disease translation
- Comparison of classification models with different augmentation strategies

## License

This project is for educational and research purposes.

## Acknowledgments

- Dataset: nirmalsankalana/apple-leaf-disease-dataset (Kaggle)
- Research Paper: "GAN-Sim-GAN: Generative Data Augmentation for Apple Leaf Disease Classification" (IEEE)
