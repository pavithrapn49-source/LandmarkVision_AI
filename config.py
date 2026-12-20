
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset"
RAW_DIR = DATASET_DIR / "raw"

TRAIN_DIR = DATASET_DIR / "train"
VALIDATION_DIR = DATASET_DIR / "validation"
TEST_DIR = DATASET_DIR / "test"

MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

LANDMARKS = {
    "10618": "Botanical_Garden_Jevremovac",
    "83144": "Museum_of_Folk_Architecture",
    "171772": "University_of_Chicago_Library"
}

WIKIMEDIA_CATEGORIES = {
    "Botanical_Garden_Jevremovac":
        "Category:Botanical Garden Jevremovac",

   "Museum_of_Folk_Architecture":
    "Category:Museum of Folk Architecture and Ethnography in Pyrohiv",

    "University_of_Chicago_Library":
    "Category:Joseph Regenstein Library"
}

IMAGE_SIZE = (224, 224)

IMAGES_PER_CLASS = 120

BATCH_SIZE = 16

EPOCHS = 20

LEARNING_RATE = 0.0001

RANDOM_SEED = 42

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

for folder in [
    RAW_DIR,
    TRAIN_DIR,
    VALIDATION_DIR,
    TEST_DIR,
    MODEL_DIR,
    RESULTS_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)
