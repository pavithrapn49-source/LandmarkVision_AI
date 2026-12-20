
import random
import shutil

from pathlib import Path
from PIL import Image, UnidentifiedImageError

from config import (
    RAW_DIR,
    TRAIN_DIR,
    VALIDATION_DIR,
    TEST_DIR,
    RANDOM_SEED,
    TRAIN_RATIO,
    VALIDATION_RATIO,
    TEST_RATIO
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

random.seed(RANDOM_SEED)

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp"
}


# --------------------------------------------------
# IMAGE VALIDATION
# --------------------------------------------------

def is_valid_image(image_path):

    try:

        with Image.open(image_path) as image:
            image.verify()

        return True

    except (
        UnidentifiedImageError,
        OSError,
        ValueError
    ):

        return False


# --------------------------------------------------
# GET VALID IMAGES
# --------------------------------------------------

def get_valid_images(folder):

    images = []

    for file in folder.iterdir():

        if (
            file.is_file()
            and file.suffix.lower() in IMAGE_EXTENSIONS
        ):

            if is_valid_image(file):
                images.append(file)

            else:
                print("Invalid image skipped:", file)

    return images


# --------------------------------------------------
# CLEAR PREVIOUS SPLIT DATA
# --------------------------------------------------

def clear_split_folders():

    for folder in [
        TRAIN_DIR,
        VALIDATION_DIR,
        TEST_DIR
    ]:

        if folder.exists():

            shutil.rmtree(folder)

        folder.mkdir(
            parents=True,
            exist_ok=True
        )


# --------------------------------------------------
# CREATE DATASET SPLITS
# --------------------------------------------------

def split_dataset():

    print("\n" + "=" * 55)
    print("        LANDMARKVISION AI")
    print("          DATASET PREPARATION")
    print("=" * 55)

    # Verify split ratios
    total_ratio = (
        TRAIN_RATIO
        + VALIDATION_RATIO
        + TEST_RATIO
    )

    if abs(total_ratio - 1.0) > 0.001:

        raise ValueError(
            "Dataset split ratios must add up to 1.0"
        )

    if not RAW_DIR.exists():

        raise FileNotFoundError(
            f"Raw dataset folder not found: {RAW_DIR}"
        )

    # Ignore backup and other non-class folders
    class_folders = [
        folder
        for folder in RAW_DIR.iterdir()
        if folder.is_dir()
        and not folder.name.endswith("_backup")
        and folder.name not in {
            "train",
            "validation",
            "test"
        }
    ]

    if not class_folders:

        raise ValueError(
            "No landmark class folders found in raw dataset."
        )

    print("\nLandmark classes found:", len(class_folders))

    clear_split_folders()

    summary = {}

    for class_folder in sorted(class_folders):

        class_name = class_folder.name

        print("\nProcessing:", class_name)

        images = get_valid_images(class_folder)

        random.shuffle(images)

        total_images = len(images)

        if total_images < 3:

            print(
                "Not enough images. Skipping:",
                class_name
            )

            continue

        train_count = int(
            total_images * TRAIN_RATIO
        )

        validation_count = int(
            total_images * VALIDATION_RATIO
        )

        test_count = (
            total_images
            - train_count
            - validation_count
        )

        train_images = images[:train_count]

        validation_images = images[
            train_count:
            train_count + validation_count
        ]

        test_images = images[
            train_count + validation_count:
        ]

        splits = {
            TRAIN_DIR: train_images,
            VALIDATION_DIR: validation_images,
            TEST_DIR: test_images
        }

        for destination_root, image_list in splits.items():

            destination_folder = (
                destination_root / class_name
            )

            destination_folder.mkdir(
                parents=True,
                exist_ok=True
            )

            for image_path in image_list:

                destination_path = (
                    destination_folder
                    / image_path.name
                )

                shutil.copy2(
                    image_path,
                    destination_path
                )

        summary[class_name] = {
            "total": total_images,
            "train": len(train_images),
            "validation": len(validation_images),
            "test": len(test_images)
        }

        print("Total images:", total_images)
        print("Training:", len(train_images))
        print("Validation:", len(validation_images))
        print("Testing:", len(test_images))

    # --------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("              DATASET SPLIT SUMMARY")
    print("=" * 65)

    print(
        f"{'Landmark':35}"
        f"{'Total':>8}"
        f"{'Train':>8}"
        f"{'Val':>8}"
        f"{'Test':>8}"
    )

    print("-" * 65)

    total_train = 0
    total_validation = 0
    total_test = 0

    for class_name, counts in summary.items():

        print(
            f"{class_name[:35]:35}"
            f"{counts['total']:8}"
            f"{counts['train']:8}"
            f"{counts['validation']:8}"
            f"{counts['test']:8}"
        )

        total_train += counts["train"]
        total_validation += counts["validation"]
        total_test += counts["test"]

    print("-" * 65)

    print(
        f"{'TOTAL':35}"
        f"{total_train + total_validation + total_test:8}"
        f"{total_train:8}"
        f"{total_validation:8}"
        f"{total_test:8}"
    )

    print("\nDataset preparation completed successfully!")


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    split_dataset()
