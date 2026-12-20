
import json
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from config import (
    TRAIN_DIR,
    VALIDATION_DIR,
    MODEL_DIR,
    RESULTS_DIR,
    IMAGE_SIZE,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    RANDOM_SEED
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

tf.random.set_seed(RANDOM_SEED)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("\nLANDMARKVISION AI")
print("MobileNetV2 Model Training")
print("-" * 50)


# --------------------------------------------------
# LOAD DATASETS
# --------------------------------------------------

train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=True,
    seed=RANDOM_SEED
)

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    VALIDATION_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

class_names = train_dataset.class_names
number_of_classes = len(class_names)

if number_of_classes < 2:
    raise ValueError("At least two landmark classes are required.")

if validation_dataset.class_names != class_names:
    raise ValueError("Training and validation classes do not match.")

print("\nDetected landmark classes:")
for class_name in class_names:
    print("-", class_name)

print("\nTotal classes:", number_of_classes)


# --------------------------------------------------
# SAVE CLASS NAMES
# --------------------------------------------------

class_names_path = MODEL_DIR / "class_names.json"

with open(class_names_path, "w") as file:
    json.dump(class_names, file, indent=4)


# --------------------------------------------------
# OPTIMIZE DATA PIPELINE
# --------------------------------------------------

AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(
    buffer_size=AUTOTUNE
)

validation_dataset = validation_dataset.prefetch(
    buffer_size=AUTOTUNE
)


# --------------------------------------------------
# DATA AUGMENTATION
# --------------------------------------------------

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.10),
    layers.RandomZoom(0.10),
    layers.RandomContrast(0.10)
])


# --------------------------------------------------
# LOAD MOBILENETV2
# --------------------------------------------------

base_model = MobileNetV2(
    input_shape=(
        IMAGE_SIZE[0],
        IMAGE_SIZE[1],
        3
    ),
    include_top=False,
    weights="imagenet"
)

# Freeze pretrained layers initially
base_model.trainable = False


# --------------------------------------------------
# BUILD CLASSIFICATION MODEL
# --------------------------------------------------

inputs = layers.Input(
    shape=(
        IMAGE_SIZE[0],
        IMAGE_SIZE[1],
        3
    )
)

x = data_augmentation(inputs)

x = preprocess_input(x)

x = base_model(
    x,
    training=False
)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.30)(x)

x = layers.Dense(
    128,
    activation="relu"
)(x)

x = layers.Dropout(0.20)(x)

outputs = layers.Dense(
    number_of_classes,
    activation="softmax"
)(x)

model = models.Model(
    inputs=inputs,
    outputs=outputs
)


# --------------------------------------------------
# COMPILE MODEL
# --------------------------------------------------

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nModel architecture:")
model.summary()


# --------------------------------------------------
# CALLBACKS
# --------------------------------------------------

best_model_path = MODEL_DIR / "best_landmark_model.keras"

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(best_model_path),
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        min_lr=1e-7,
        verbose=1
    )
]


# --------------------------------------------------
# TRAIN MODEL
# --------------------------------------------------

print("\nStarting model training...\n")

history = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=EPOCHS,
    callbacks=callbacks
)


# --------------------------------------------------
# SAVE FINAL MODEL
# --------------------------------------------------

final_model_path = MODEL_DIR / "landmark_recognition_model.keras"

model.save(final_model_path)

print("\nModel saved:", final_model_path)


# --------------------------------------------------
# SAVE TRAINING HISTORY
# --------------------------------------------------

history_path = RESULTS_DIR / "training_history.json"

with open(history_path, "w") as file:

    json.dump(
        history.history,
        file,
        indent=4
    )


# --------------------------------------------------
# PLOT ACCURACY
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Landmark Recognition - Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")

plt.legend()
plt.grid(True)

plt.savefig(
    RESULTS_DIR / "accuracy_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# PLOT LOSS
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("Landmark Recognition - Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.legend()
plt.grid(True)

plt.savefig(
    RESULTS_DIR / "loss_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# --------------------------------------------------
# FINAL RESULTS
# --------------------------------------------------

best_validation_accuracy = max(
    history.history["val_accuracy"]
)

print("\n" + "=" * 50)
print("MODEL TRAINING COMPLETED")
print("=" * 50)

print(
    f"Best validation accuracy: "
    f"{best_validation_accuracy * 100:.2f}%"
)

print("\nGenerated files:")
print("- models/best_landmark_model.keras")
print("- models/landmark_recognition_model.keras")
print("- models/class_names.json")
print("- results/training_history.json")
print("- results/accuracy_plot.png")
print("- results/loss_plot.png")
