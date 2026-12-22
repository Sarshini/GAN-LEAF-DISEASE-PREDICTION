# PROJECT MASTER PROMPT
## GAN-Sim-GAN: AI-Based Apple Leaf Disease Classification Using Generative Data Augmentation

Act as a Senior AI/ML Engineer, Deep Learning Researcher, Python Backend Developer, React Frontend Developer, and UI/UX Designer.

Your task is to develop a complete, functional, beginner-friendly, research-oriented web application inspired by the IEEE research paper:

**"GAN-Sim-GAN: Generative Data Augmentation for Apple Leaf Disease Classification."**

Do not generate a static demo or a frontend-only application. Build a working full-stack application with an actual trained deep learning model, real image prediction, model evaluation, and an optional GAN-based image augmentation pipeline.

Develop the project phase by phase. Complete and test each phase before moving to the next one.

---

# 1. PROJECT OVERVIEW

Project Name:
GAN-Sim-GAN

Full Title:
Generative Data Augmentation for Apple Leaf Disease Classification Using Deep Learning

Main Objective:

Develop an AI-powered web application that identifies apple leaf diseases from uploaded images.

The application should:
1. Accept an apple leaf image from the user.
2. Validate the uploaded image.
3. Preprocess the image.
4. Pass it to a trained DenseNet121 classification model.
5. Identify the disease category.
6. Display the predicted class and confidence score.
7. Generate an explainability visualization using Grad-CAM.
8. Display relevant disease information.
9. Process images without permanently storing them.

The machine learning component should also support GAN-inspired synthetic image generation to increase training-data diversity.

# 2. DATASET CONFIGURATION

Use this Kaggle dataset:

Dataset Owner: nirmalsankalana

Dataset Name: Apple Leaf Disease Dataset

Kaggle Identifier:
nirmalsankalana/apple-leaf-disease-dataset

Download code:

```python
import kagglehub

path = kagglehub.dataset_download(
    "nirmalsankalana/apple-leaf-disease-dataset"
)

print("Dataset location:", path)
```

The dataset description identifies three classes:

1. Scab (the dataset description may contain the misspelling "scrab"; normalize it to "scab" internally).
2. Rust.
3. Healthy.

Important dataset requirements:

- Inspect the actual downloaded directory before implementing preprocessing.
- Do not assume class folder names or image counts.
- Automatically identify image files and class directories.
- Print the number of images in each class.
- Check for corrupted images.
- Detect exact and near-duplicate images where practical.
- Normalize class names consistently.
- Generate a dataset report.
- Preserve a record of the original dataset source.

Class configuration:

```python
CLASS_NAMES = [
    "scab",
    "rust",
    "healthy"
]

NUM_CLASSES = 3
IMAGE_SIZE = 224
```

Use stratified train, validation, and test splits:

- Training: 70%
- Validation: 15%
- Testing: 15%

Avoid data leakage. If duplicate or near-duplicate images exist, keep them in the same split. Do not use test images during GAN training, augmentation, or model selection.

Do not download the entire PlantVillage dataset. Use the Kaggle dataset specified above.

# 3. TECHNOLOGY STACK

## Frontend

- React.js
- Vite
- JavaScript (JSX)
- Tailwind CSS
- React Router DOM
- Axios
- Lucide React
- Recharts

## Backend

- Python
- FastAPI
- Uvicorn
- Pydantic
- Pillow
- OpenCV
- NumPy

## Machine Learning

- PyTorch
- Torchvision
- DenseNet121
- SegNet (optional advanced segmentation component)
- GAN-based augmentation
- Grad-CAM
- Scikit-learn
- Matplotlib
- Seaborn

## Storage

No database.

Do not use:
- MongoDB
- MongoDB Atlas
- Firebase
- Supabase
- MySQL
- PostgreSQL

Do not implement:
- User registration
- Login
- Authentication
- User accounts
- Prediction history
- Saved prediction records

Uploaded images should be processed temporarily and not permanently stored.

# 4. RESEARCH IMPLEMENTATION

Use the IEEE GAN-Sim-GAN paper as the research foundation.

Implement the project in two main tracks.

## Track A: Disease Classification

Develop a DenseNet121-based apple leaf disease classifier.

The model must classify:

- Apple Scab
- Apple Rust
- Healthy Apple Leaf

Start with transfer learning using pretrained DenseNet121 weights.

Replace the final classification layer with three output classes.

Train, validate, evaluate, save, and load the trained model.

## Track B: Generative Data Augmentation

Build a modular augmentation pipeline inspired by the research paper.

The research pipeline includes:

1. Enhanced CycleGAN for cross-domain healthy leaf transformation.
2. Simulation-Based Data Augmentation (SDA).
3. SCIT-style disease translation.
4. Synthetic image generation.
5. Classification using augmented data.

Implement these components as separate modules.

### SDA implementation

Explore these components:

- Leaf segmentation.
- Background separation.
- Lesion mask generation.
- FFT-filtered noise.
- Skeleton-based lesion placement.
- Gaussian smoothing.
- Synthetic lesion texture generation.
- HSV color variation.

Use OpenCV and NumPy for the simulation components.

### SCIT implementation

Design a modular style-consistent image translation architecture containing:

- Image encoder.
- Mask encoder.
- Decoder.
- Discriminator.
- Style feature extraction using pretrained VGG19 features.
- Adversarial loss.
- Style loss.
- Identity loss.
- Cycle consistency loss.

The paper reports a style-loss weight of λsty = 2 in its selected configuration. Treat this as a research reference, not a guaranteed optimal setting for the new dataset.

### Important implementation rule

Do not pretend the complete original research pipeline has been reproduced if a component is only approximated.

Implement and test the classification baseline first.

Then implement simulation-based augmentation.

Finally, implement the advanced GAN components as an optional training track.

If the current Kaggle dataset does not provide the source-domain images or annotations required for a particular component, document the limitation and do not invent those inputs.

GAN training must be independent of web-app inference.

The web application should load trained model weights. It must not train GANs or classifiers whenever a user requests a prediction.

# 5. COMPLETE DEVELOPMENT PHASES

## PHASE 0 — PROJECT PLANNING AND ENVIRONMENT

Tasks:

1. Inspect the development environment.
2. Check Python and Node.js versions.
3. Create the project root directory.
4. Create separate frontend, backend, and ML training directories.
5. Create Python virtual environment.
6. Install the required packages.
7. Create a requirements.txt file.
8. Configure Git and .gitignore.
9. Create a README.md.

Recommended root directory:

```text
GAN-Sim-GAN/
```

Deliverables:

- Initial project structure.
- Environment setup instructions.
- Dependency files.
- README.
- Successful frontend and backend startup checks.

Do not start the next phase until both environments work.

## PHASE 1 — DATASET DOWNLOAD AND PREPARATION

Tasks:

1. Download the Kaggle dataset using KaggleHub.
2. Inspect its directory structure.
3. Identify the three disease classes.
4. Count the images per class.
5. Check image formats and dimensions.
6. Detect unreadable or corrupted images.
7. Detect duplicates where practical.
8. Resize images to 224 × 224 for classifier input.
9. Normalize class labels.
10. Generate stratified train, validation, and test directories.
11. Save a dataset summary report.
12. Display sample images from all three classes.

Expected structure:

```text
ml-training/
└── datasets/
    └── Apple/
        ├── original/
        ├── train/
        │   ├── scab/
        │   ├── rust/
        │   └── healthy/
        ├── validation/
        │   ├── scab/
        │   ├── rust/
        │   └── healthy/
        └── test/
            ├── scab/
            ├── rust/
            └── healthy/
```

Keep the original downloaded dataset separate from processed images.

Deliverables:

- download_dataset.py
- inspect_dataset.py
- prepare_dataset.py
- dataset_report.py
- Dataset summary
- Sample image visualization

Do not move forward until the dataset is correctly organized.

## PHASE 2 — BASELINE DEEP LEARNING MODEL

Build the first working disease classification model.

Architecture:

DenseNet121

Tasks:

1. Load the prepared dataset.
2. Implement PyTorch Dataset and DataLoader.
3. Implement image preprocessing.
4. Apply training-only transformations:
   - Horizontal flip.
   - Small rotation.
   - Random crop or resize.
   - Mild brightness and contrast variation.
5. Load pretrained DenseNet121.
6. Replace the final classification layer with three output classes.
7. Train the classification model.
8. Validate after each epoch.
9. Save the best model checkpoint.
10. Save training history.
11. Plot accuracy and loss graphs.

Use GPU if available; otherwise provide a CPU-compatible training configuration.

Use reproducible random seeds.

Implement early stopping and learning-rate scheduling.

Do not use test data for hyperparameter tuning.

Deliverables:

- dataset.py
- transforms.py
- model.py
- train_classifier.py
- evaluate_classifier.py
- checkpoint.pth
- training_history.json
- accuracy_plot.png
- loss_plot.png

The baseline classifier must work before implementing GAN training.

## PHASE 3 — SIMULATION-BASED DATA AUGMENTATION

Develop a separate simulation augmentation module inspired by the paper.

Tasks:

1. Read training images.
2. Identify leaf regions using image-processing techniques.
3. Separate the leaf from the background.
4. Generate synthetic lesion masks.
5. Apply lesion placement inside the leaf region.
6. Use Gaussian smoothing for lesion boundaries.
7. Generate realistic texture variations.
8. Apply HSV-based color variation.
9. Save generated samples separately.
10. Visualize original images and generated images side by side.

Use OpenCV, NumPy, and Pillow.

Keep all generated images inside the training dataset.

Never generate augmented versions of validation or test images.

Create a configuration file to control:

- Number of generated images.
- Lesion size.
- Lesion density.
- Color variation.
- Texture strength.
- Random seed.

Deliverables:

- leaf_segmentation.py
- lesion_generator.py
- texture_generator.py
- color_variation.py
- simulation_augmentation.py
- augmentation_visualizer.py

Document that simulation-generated images are synthetic and must be visually checked.

## PHASE 4 — GAN-BASED GENERATIVE AUGMENTATION

Develop the advanced GAN components as independent modules.

### Component A: CycleGAN

Implement:

- Generator A-to-B.
- Generator B-to-A.
- Two discriminators.
- Adversarial loss.
- Cycle consistency loss.
- Identity loss.

The original paper uses healthy soybean leaf images as a source domain for transformation into healthy apple-like leaves.

Do not claim to reproduce this experiment unless suitable source-domain data is available.

If suitable data is unavailable, implement the architecture as an optional research module and clearly document the missing data requirement.

### Component B: SCIT-inspired architecture

Implement:

- Image encoder.
- Mask encoder.
- Decoder.
- Discriminator.
- VGG19 feature extractor.
- Style loss.
- Adversarial loss.
- Identity loss.
- Cycle consistency loss.

Use configurable loss weights and training settings.

### Component C: Training

Tasks:

1. Prepare training domains and masks.
2. Train using GPU when available.
3. Save checkpoints.
4. Record generator and discriminator losses.
5. Save generated image samples after selected epochs.
6. Detect training instability.
7. Allow training to resume from checkpoints.

Provide a lightweight configuration for experimentation.

Do not require GAN training to run the web application.

Deliverables:

- cyclegan/
- scit/
- generators.py
- discriminators.py
- losses.py
- train_cyclegan.py
- train_scit.py
- generate_synthetic_images.py
- GAN configuration files

## PHASE 5 — AUGMENTED CLASSIFIER TRAINING

Compare classification models trained under different conditions.

Experiment A:
Original training data + traditional augmentation.

Experiment B:
Original training data + simulation-based augmentation.

Experiment C:
Original training data + GAN-generated augmentation, if valid synthetic samples are available.

Experiment D:
Original training data + simulation-based + GAN-generated augmentation.

Use the same test set for every experiment.

Train DenseNet121 for all configurations.

Optionally compare:

- ResNet18
- VGG11
- ShuffleNetV2

Measure:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Per-class performance

Do not invent experimental results.

Generate reports using the actual results obtained from training.

Deliverables:

- experiment_runner.py
- compare_models.py
- metrics.json
- confusion_matrix.png
- classification_report.txt
- experiment_comparison.png

## PHASE 6 — EXPLAINABLE AI

Implement Grad-CAM for the final DenseNet121 model.

Tasks:

1. Identify the target convolutional layer.
2. Generate activation maps.
3. Calculate gradients for the predicted class.
4. Create heatmaps.
5. Overlay heatmaps on uploaded leaf images.
6. Display the original image and Grad-CAM result.

The visualization must help users understand which image regions influenced the model's prediction.

Do not claim Grad-CAM is a medical or scientific proof of disease location.

Deliverables:

- gradcam.py
- visualization.py
- Grad-CAM output examples.

## PHASE 7 — FASTAPI BACKEND

Create a production-style Python FastAPI backend.

Required endpoints:

GET /api/health

Returns backend status and model availability.

POST /api/predict

Accepts an uploaded image and returns:

- Predicted class.
- Confidence score.
- Probabilities for all three classes.
- Grad-CAM image or visualization result.
- Disease description.
- Prediction processing time.

GET /api/diseases

Returns the three supported disease classes and their descriptions.

GET /api/model-info

Returns:

- Model architecture.
- Number of classes.
- Image input size.
- Model version.
- Available model information.

GET /api/metrics

Returns actual evaluation metrics loaded from the saved evaluation report.

Backend requirements:

1. Load trained weights when the application starts.
2. Use the same preprocessing as training.
3. Validate uploaded file types.
4. Validate image dimensions and file size.
5. Handle invalid and corrupted images.
6. Return understandable error messages.
7. Configure CORS for the frontend.
8. Process images in memory or temporary storage.
9. Remove temporary files after processing.
10. Never store uploaded images permanently.
11. Do not create database connections.

If model weights are missing, return a clear model-not-ready status instead of producing fake predictions.

Deliverables:

- app/main.py
- app/routes/prediction.py
- app/services/predictor.py
- app/services/preprocessing.py
- app/services/gradcam.py
- app/services/disease_info.py
- app/config.py
- requirements.txt

## PHASE 8 — REACT FRONTEND

Build a modern, professional, responsive React application.

Design direction:

- Modern AI agriculture dashboard.
- Green and white visual theme.
- Professional typography.
- Clean card-based layout.
- Smooth animations.
- Responsive design.
- Accessible controls.
- Mobile-first experience.

Use React, Vite, Tailwind CSS, React Router DOM, Axios, Lucide React, and Recharts.

### Page 1: Home

Include:

- Navigation bar.
- Hero section.
- Project title.
- Short project explanation.
- Apple leaf disease detection call-to-action.
- How it works section.
- Supported disease classes.
- AI model overview.
- Project technology section.
- Footer.

### Page 2: Disease Detection

Include:

- Image upload area.
- Drag-and-drop upload.
- Image preview.
- Supported file formats.
- Upload validation.
- Remove image option.
- Predict Disease button.
- Loading indicator during prediction.

Do not allow prediction before a valid image is selected.

### Page 3: Prediction Results

Display:

- Uploaded leaf image.
- Predicted disease.
- Confidence percentage.
- Probability distribution for all three classes.
- Grad-CAM heatmap.
- Disease information.
- Prediction processing time.
- Try Again button.

Use actual API responses.

Do not hardcode predictions or confidence values.

### Page 4: About Project

Include:

- Project introduction.
- Research motivation.
- GAN-Sim-GAN concept.
- Research-inspired workflow.
- Dataset information.
- Technologies used.
- Project limitations.

Clearly distinguish the original research methodology from the simplified implementation.

### Page 5: Model Performance

Display actual evaluation data:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.
- Per-class metrics.
- Training and validation graphs.
- Model comparison results, if available.

Never display fabricated metrics.

If evaluation files do not exist, show an informative message such as "Model evaluation has not been completed."

### Frontend components

Create reusable components:

- Navbar
- Footer
- HeroSection
- UploadBox
- ImagePreview
- PredictionCard
- ConfidenceChart
- GradCAMViewer
- DiseaseCard
- MetricCard
- ConfusionMatrix
- LoadingSpinner
- ErrorMessage

Use a reusable Axios API service.

Store no user accounts, uploaded images, or prediction history.

## PHASE 9 — FRONTEND AND BACKEND INTEGRATION

Connect React to FastAPI.

Tasks:

1. Configure the API base URL.
2. Connect backend health status.
3. Connect image upload.
4. Connect prediction endpoint.
5. Display real model results.
6. Display Grad-CAM visualization.
7. Connect disease information.
8. Connect model metrics.
9. Implement loading states.
10. Implement API error handling.
11. Test large and invalid uploads.
12. Test the complete user workflow.

Expected user workflow:

Open Website
→ Navigate to Disease Detection
→ Upload Apple Leaf Image
→ Preview Image
→ Click Predict
→ FastAPI Processes Image
→ DenseNet121 Predicts Disease
→ Grad-CAM Generates Visualization
→ Results Displayed on React Frontend

## PHASE 10 — TESTING AND QUALITY ASSURANCE

Test the entire project.

Backend tests:

- Health endpoint.
- Valid image prediction.
- Invalid image upload.
- Unsupported file format.
- Corrupted image.
- Missing model weights.
- Disease information endpoint.
- Model information endpoint.

Frontend tests:

- Page navigation.
- Image upload.
- Image preview.
- Remove image.
- Prediction loading state.
- Results display.
- API error handling.
- Mobile responsiveness.

Machine learning tests:

- Dataset integrity.
- Class mapping.
- Data split integrity.
- Model checkpoint loading.
- Prediction output dimensions.
- Probability sum.
- Evaluation metrics.

Verify that no validation or test images were used in training augmentation.

Deliverables:

- Backend tests.
- Frontend tests.
- ML validation tests.
- Testing report.

## PHASE 11 — DEPLOYMENT AND DOCUMENTATION

Prepare the project for deployment.

Frontend:

- Build using Vite.
- Configure production API URL.
- Prepare deployment on Vercel.

Backend:

- Configure production FastAPI server.
- Prepare deployment on a Python-compatible hosting platform.
- Configure model checkpoint access.
- Handle model loading and memory requirements.

Do not assume the hosting platform has a GPU.

If the deployment environment cannot support the model efficiently, document the limitations and recommend a suitable inference environment.

Documentation:

Create a detailed README.md containing:

1. Project overview.
2. Problem statement.
3. Research motivation.
4. Dataset details.
5. Technology stack.
6. Project architecture.
7. Folder structure.
8. Installation instructions.
9. Dataset preparation.
10. Model training.
11. GAN augmentation.
12. Backend startup.
13. Frontend startup.
14. API documentation.
15. Testing instructions.
16. Deployment instructions.
17. Limitations.
18. Future enhancements.

Also create:

- PROJECT_REPORT.md
- API_DOCUMENTATION.md
- MODEL_TRAINING_GUIDE.md
- DATASET_GUIDE.md

# 6. RECOMMENDED PROJECT STRUCTURE

Create the following structure and adjust it when technically necessary:

```text
GAN-Sim-GAN/
│
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── assets/
│   │   ├── components/
│   │   ├── pages/
│   │   │   ├── Home.jsx
│   │   │   ├── Detect.jsx
│   │   │   ├── Results.jsx
│   │   │   ├── About.jsx
│   │   │   └── ModelPerformance.jsx
│   │   ├── services/
│   │   │   └── api.js
│   │   ├── App.jsx
│   │   ├── main.jsx
│   │   └── index.css
│   ├── package.json
│   └── vite.config.js
│
├── backend/
│   ├── app/
│   │   ├── routes/
│   │   ├── services/
│   │   ├── models/
│   │   ├── schemas/
│   │   ├── config.py
│   │   └── main.py
│   ├── tests/
│   ├── requirements.txt
│   └── .env.example
│
├── ml-training/
│   ├── datasets/
│   ├── checkpoints/
│   ├── reports/
│   ├── classification/
│   ├── simulation/
│   ├── cyclegan/
│   ├── scit/
│   ├── evaluation/
│   ├── download_dataset.py
│   ├── inspect_dataset.py
│   ├── prepare_dataset.py
│   └── train.py
│
├── docs/
│   ├── PROJECT_REPORT.md
│   ├── API_DOCUMENTATION.md
│   ├── DATASET_GUIDE.md
│   └── MODEL_TRAINING_GUIDE.md
│
├── .gitignore
└── README.md
```

# 7. DEVELOPMENT RULES FOR THE AI IDE

Follow these rules throughout the development:

1. Work phase by phase.
2. Do not skip phases.
3. Do not generate the entire project in a single response.
4. Explain each important implementation in beginner-friendly language.
5. Provide exact PowerShell commands for Windows.
6. Create complete working files, not incomplete code snippets.
7. Maintain consistent file names, imports, and API routes.
8. Do not leave placeholder functions in completed phases.
9. Do not use fake model predictions.
10. Do not fabricate training results or accuracy.
11. Do not use a database.
12. Do not add authentication or prediction history.
13. Do not permanently store uploaded images.
14. Keep GAN training separate from inference.
15. Make CPU-compatible code where possible.
16. Use GPU automatically when available.
17. Handle missing datasets and model weights gracefully.
18. Add comments to complex machine learning operations.
19. Avoid unnecessary dependencies.
20. Test code after creating each important module.

When a phase is completed:

- List the files created.
- Explain what each file does.
- Provide the exact commands to run.
- Show expected output.
- Explain how to verify that the phase works.
- Mention any remaining limitations.
- Wait for my approval before moving to the next phase.

If an error occurs, troubleshoot it before continuing.

If the AI IDE cannot complete a research component accurately, explain the limitation instead of pretending it is implemented.

# 8. FINAL EXPECTED APPLICATION

The completed application should allow a user to:

1. Open the GAN-Sim-GAN website.
2. Upload an apple leaf image.
3. Receive an actual AI classification.
4. Identify whether the leaf is Scab, Rust, or Healthy.
5. View prediction confidence.
6. View probability distribution.
7. View Grad-CAM visualization.
8. Read disease information.
9. Explore the research methodology.
10. View actual model performance and evaluation results.

The complete project should have a functional React frontend, FastAPI backend, trained PyTorch model, research-inspired data augmentation modules, and proper technical documentation.

# 9. START DEVELOPMENT NOW

Start with PHASE 0 only.

First inspect the existing project directory and environment.

Do not overwrite existing files without checking them.

Then:

1. Explain the project architecture.
2. Create the folder structure.
3. Set up the Python environment.
4. Set up the React + Vite frontend.
5. Install the initial dependencies.
6. Verify that frontend and backend start successfully.

After completing PHASE 0, stop and wait for my confirmation before starting PHASE 1.

Remember: Build a real, functional, research-oriented application, not just a UI prototype.