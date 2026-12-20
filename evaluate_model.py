
import json
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from config import (
    TEST_DIR,
    MODEL_DIR,
    RESULTS_DIR,
    IMAGE_SIZE,
    BATCH_SIZE
)


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

model_path = MODEL_DIR / "best_landmark_model.keras"

print("\nLANDMARKVISION AI")
print("MODEL EVALUATION")
print("-" * 50)

if not model_path.exists():
    raise FileNotFoundError(
        f"Trained model not found: {model_path}"
    )

model = tf.keras.models.load_model(model_path)

# Recompile for integer-labelled test data.
# This does not change the trained model weights.
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("Trained model loaded successfully.")


# --------------------------------------------------
# LOAD CLASS NAMES
# --------------------------------------------------

class_names_path = MODEL_DIR / "class_names.json"

with open(class_names_path, "r") as file:
    class_names = json.load(file)

print("\nLandmark classes:")
for name in class_names:
    print("-", name)


# --------------------------------------------------
# LOAD TEST DATASET
# --------------------------------------------------

test_dataset = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

if test_dataset.class_names != class_names:
    raise ValueError(
        "Test dataset classes do not match model classes."
    )

print("\nTest dataset loaded successfully.")


# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------

print("\nEvaluating model...")

test_loss, test_accuracy = model.evaluate(
    test_dataset,
    verbose=1
)


# --------------------------------------------------
# GENERATE PREDICTIONS
# --------------------------------------------------

true_labels = np.concatenate([
    labels.numpy()
    for _, labels in test_dataset
])

predictions = model.predict(
    test_dataset,
    verbose=1
)

predicted_labels = np.argmax(
    predictions,
    axis=1
)


# --------------------------------------------------
# CLASSIFICATION REPORT
# --------------------------------------------------

report = classification_report(
    true_labels,
    predicted_labels,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print("=" * 60)
print(report)


# --------------------------------------------------
# CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(
    true_labels,
    predicted_labels,
    labels=list(range(len(class_names)))
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

fig, ax = plt.subplots(figsize=(10, 8))

display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    xticks_rotation=30
)

plt.title("Landmark Recognition - Confusion Matrix")
plt.tight_layout()

confusion_path = RESULTS_DIR / "confusion_matrix.png"

plt.savefig(
    confusion_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# SAVE EVALUATION REPORT
# --------------------------------------------------

report_path = RESULTS_DIR / "evaluation_report.txt"

with open(report_path, "w") as file:

    file.write("LANDMARKVISION AI - MODEL EVALUATION\n\n")

    file.write(
        f"Test Accuracy: {test_accuracy * 100:.2f}%\n"
    )

    file.write(
        f"Test Loss: {test_loss:.4f}\n\n"
    )

    file.write(report)

    file.write("\n\nConfusion Matrix:\n")

    file.write(str(cm))


# --------------------------------------------------
# FINAL RESULTS
# --------------------------------------------------

print("\n" + "=" * 55)
print("MODEL EVALUATION COMPLETED")
print("=" * 55)

print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")

print("\nSaved files:")
print("- results/evaluation_report.txt")
print("- results/confusion_matrix.png")
