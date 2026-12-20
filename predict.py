
import sys
import json
import numpy as np
import tensorflow as tf

from PIL import Image, UnidentifiedImageError

from config import (
    MODEL_DIR,
    IMAGE_SIZE
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MODEL_PATH = MODEL_DIR / "best_landmark_model.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. "
            "Please run train_model.py first."
        )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    return model


# --------------------------------------------------
# LOAD CLASS NAMES
# --------------------------------------------------

def load_class_names():

    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(
            "Class names file not found."
        )

    with open(CLASS_NAMES_PATH, "r") as file:
        class_names = json.load(file)

    return class_names


# --------------------------------------------------
# PREPROCESS INPUT IMAGE
# --------------------------------------------------

def preprocess_image(image_path):

    try:

        image = Image.open(image_path).convert("RGB")

        image = image.resize(IMAGE_SIZE)

        image_array = np.array(
            image,
            dtype=np.float32
        )

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        return image_array

    except (
        UnidentifiedImageError,
        OSError,
        ValueError
    ) as error:

        raise ValueError(
            f"Unable to process image: {error}"
        )


# --------------------------------------------------
# PREDICT LANDMARK
# --------------------------------------------------

def predict_landmark(
    model,
    class_names,
    image_path
):

    image_array = preprocess_image(image_path)

    predictions = model.predict(
        image_array,
        verbose=0
    )

    predicted_index = int(
        np.argmax(predictions[0])
    )

    predicted_class = class_names[predicted_index]

    confidence = float(
        predictions[0][predicted_index]
    ) * 100

    print("\n" + "=" * 55)
    print("          LANDMARKVISION AI")
    print("          PREDICTION RESULT")
    print("=" * 55)

    print("\nInput image:", image_path)

    print("\nPredicted landmark:")
    print(predicted_class.replace("_", " "))

    print(f"\nPrediction confidence: {confidence:.2f}%")

    print("\nClass probabilities:")

    for name, probability in zip(
        class_names,
        predictions[0]
    ):

        print(
            f"{name.replace('_', ' ')}: "
            f"{probability * 100:.2f}%"
        )

    print("\n" + "=" * 55)

    return predicted_class, confidence


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    if len(sys.argv) < 2:

        print("\nUsage:")
        print("python predict.py path/to/image.jpg")

        return

    image_path = sys.argv[1]

    print("\nLoading trained landmark recognition model...")

    model = load_model()

    class_names = load_class_names()

    print("Model loaded successfully!")

    predict_landmark(
        model,
        class_names,
        image_path
    )


if __name__ == "__main__":
    main()
