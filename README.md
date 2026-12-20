# LandmarkVision AI – Deep Learning Based Landmark Recognition System

## 1. Project Overview

LandmarkVision AI is an image classification system that identifies landmarks from uploaded photographs using Deep Learning and Transfer Learning.

The system uses a pretrained MobileNetV2 Convolutional Neural Network (CNN) to classify images into three landmark categories.

## 2. Objectives

- Develop an automated landmark recognition system.
- Apply Transfer Learning using MobileNetV2.
- Collect and preprocess landmark images.
- Train and evaluate a multiclass image classification model.
- Predict landmark categories from new input images.

## 3. Technologies Used

- Python 3.12
- TensorFlow / Keras
- MobileNetV2
- NumPy
- Matplotlib
- Scikit-learn
- Pillow
- Wikimedia Commons API

## 4. Dataset

The dataset contains 360 images across three classes.

| Landmark Class | Images |
|---|---:|
| Botanical Garden Jevremovac | 120 |
| Museum of Folk Architecture | 120 |
| University of Chicago Library | 120 |
| **Total** | **360** |

Images were collected from Wikimedia Commons and validated before processing.

**Dataset source notes:** The University of Chicago Library class uses images from the Joseph Regenstein Library category. The Museum of Folk Architecture class uses images from the Museum of Folk Architecture and Ethnography in Pyrohiv category. These source choices should be considered when interpreting the model's classification results.

## 5. Dataset Preparation

The dataset was divided into:

- Training: 70% (252 images)
- Validation: 15% (54 images)
- Testing: 15% (54 images)

Images were resized to 224 × 224 pixels.

Data augmentation techniques included:
- Random horizontal flipping
- Random rotation
- Random zoom
- Random contrast

## 6. Model Architecture

MobileNetV2 was used as the pretrained feature extraction network.

The classification architecture includes:

1. Input image layer
2. Data augmentation
3. MobileNetV2 feature extraction
4. Global Average Pooling
5. Dropout
6. Dense layer with 128 neurons
7. Softmax output layer with three classes

The pretrained MobileNetV2 layers were frozen during the initial training stage.

## 7. Model Training

- Image size: 224 × 224
- Batch size: 16
- Maximum epochs: 20
- Optimizer: Adam
- Learning rate: 0.0001
- Loss function: Categorical Crossentropy

Early stopping, learning-rate reduction and model checkpoint callbacks were used.

## 8. Model Evaluation

The trained model achieved the following results on the held-out test dataset:

| Metric | Result |
|---|---:|
| Test Accuracy | 94.44% |
| Test Loss | 0.2957 |
| Macro F1-score | 94% |

### Class-wise F1-score

| Class | F1-score |
|---|---:|
| Botanical Garden Jevremovac | 0.94 |
| Museum of Folk Architecture | 0.97 |
| University of Chicago Library | 0.91 |

The evaluation also includes a classification report and confusion matrix.

## 9. Project Structure

```text
LandmarkVision_AI/
│
├── dataset/
│   ├── raw/
│   ├── train/
│   ├── validation/
│   └── test/
│
├── models/
│   ├── best_landmark_model.keras
│   ├── landmark_recognition_model.keras
│   └── class_names.json
│
├── results/
│   ├── training_history.json
│   ├── accuracy_plot.png
│   ├── loss_plot.png
│   ├── confusion_matrix.png
│   └── evaluation_report.txt
│
├── config.py
├── download_landmark_images.py
├── prepare_dataset.py
├── train_model.py
├── evaluate_model.py
├── predict.py
├── requirements.txt
└── README.md
```

## 10. Installation and Execution

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd LandmarkVision_AI
```

### Step 2: Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Prepare the dataset

```bash
python prepare_dataset.py
```

### Step 5: Train the model

```bash
python train_model.py
```

### Step 6: Evaluate the model

```bash
python evaluate_model.py
```

### Step 7: Predict a landmark

```bash
python predict.py path/to/your/image.jpg
```

The trained model and class names must be available in the models directory.

## 11. Prediction Output

The prediction system provides:

- Predicted landmark name
- Prediction confidence
- Probability scores for all three landmark classes

Note: The current classifier always selects one of its three known classes. It does not yet include an unknown-landmark rejection mechanism.

## 12. Future Enhancements

- Add more landmark categories.
- Expand and diversify the image dataset.
- Develop a web-based image upload interface.
- Implement unknown-landmark detection.
- Improve generalization using additional training images.
- Deploy the trained model as an online application.

## 13. Conclusion

LandmarkVision AI demonstrates how Deep Learning and Transfer Learning can be applied to landmark image classification.

Using MobileNetV2, the system achieved 94.44% accuracy on its held-out test dataset across three landmark classes.

The project provides a foundation for developing more advanced landmark recognition applications.