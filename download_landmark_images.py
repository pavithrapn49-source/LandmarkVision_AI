
import io
import time
import requests

from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

from config import (
    RAW_DIR,
    WIKIMEDIA_CATEGORIES,
    IMAGES_PER_CLASS
)

# --------------------------------------------------
# WIKIMEDIA API CONFIGURATION
# --------------------------------------------------

API_URL = "https://commons.wikimedia.org/w/api.php"

# Replace this with your actual email address
CONTACT_EMAIL = "pavithrapn49@gmail.com"

session = requests.Session()

session.headers.update({
    "User-Agent": f"LandmarkVisionAI/1.0 ({CONTACT_EMAIL})"
})


# --------------------------------------------------
# GET IMAGE URLS FROM WIKIMEDIA
# --------------------------------------------------

def get_image_urls(category):

    continuation = {}
    seen = set()

    while True:

        params = {
            "action": "query",
            "generator": "categorymembers",
            "gcmtitle": category,
            "gcmtype": "file",
            "gcmlimit": 50,
            "prop": "imageinfo",
            "iiprop": "url",
            "iiurlwidth": 512,
            "format": "json",
            **continuation
        }

        data = None

        # Retry API requests up to 4 times
        for attempt in range(4):

            try:
                response = session.get(
                    API_URL,
                    params=params,
                    timeout=30
                )

                if response.status_code == 429:
                    wait = int(
                        response.headers.get("Retry-After", 30)
                    )
                    wait = min(max(wait, 5), 120)

                    print(f"Rate limited. Waiting {wait} seconds...")
                    time.sleep(wait)
                    continue

                response.raise_for_status()
                data = response.json()

                if "error" in data:
                    print("Wikimedia API error:", data["error"])
                    return

                break

            except (
                requests.RequestException,
                ValueError
            ) as error:

                print(
                    f"API attempt {attempt + 1} failed: {error}"
                )

                if attempt < 3:
                    time.sleep(5 * (attempt + 1))

        if data is None:
            print("Unable to retrieve this category. Skipping.")
            return

        pages = data.get(
            "query", {}
        ).get("pages", {})

        if not pages:
            break

        for page in pages.values():

            title = page.get("title")

            if not title or title in seen:
                continue

            seen.add(title)

            image_info = page.get("imageinfo", [])

            if image_info:

                url = (
                    image_info[0].get("thumburl")
                    or image_info[0].get("url")
                )

                if url:
                    yield url

        continuation = data.get("continue", {})

        if not continuation:
            break

        time.sleep(0.5)


# --------------------------------------------------
# VALIDATE EXISTING IMAGES
# --------------------------------------------------

def is_valid_image(path):

    try:
        with Image.open(path) as image:
            image.verify()

        return True

    except Exception:
        return False


# --------------------------------------------------
# DOWNLOAD AND SAVE IMAGE
# --------------------------------------------------

def download_image(url, destination):

    for attempt in range(4):

        try:

            response = session.get(
                url,
                timeout=30
            )

            if response.status_code == 429:

                wait = min(30 * (attempt + 1), 120)
                print(f"Download rate limited. Waiting {wait} seconds...")
                time.sleep(wait)
                continue

            response.raise_for_status()

            image = Image.open(
                io.BytesIO(response.content)
            )

            image = image.convert("RGB")

            image.thumbnail((512, 512))

            if image.width < 100 or image.height < 100:

                print("Image too small. Skipping.")
                return False

            image.save(
                destination,
                format="JPEG",
                quality=90
            )

            return True

        except (
            requests.RequestException,
            UnidentifiedImageError,
            OSError,
            ValueError
        ) as error:

            print(
                f"Download attempt {attempt + 1} failed: {error}"
            )

            time.sleep(3 * (attempt + 1))

    return False


# --------------------------------------------------
# DOWNLOAD IMAGES FOR ONE LANDMARK
# --------------------------------------------------

def download_landmark(name, category):

    folder = RAW_DIR / name

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    # Count valid existing JPG images
    existing_images = [
        file
        for file in folder.glob("*.jpg")
        if is_valid_image(file)
    ]

    count = len(existing_images)

    print("\n" + "=" * 55)
    print("LANDMARK:", name)
    print("Existing valid images:", count)
    print("Target images:", IMAGES_PER_CLASS)
    print("=" * 55)

    if count >= IMAGES_PER_CLASS:

        print("Target image count already reached.")
        return

    # Avoid overwriting files if filenames have gaps
    next_number = 1

    for url in tqdm(
        get_image_urls(category),
        desc=name
    ):

        if count >= IMAGES_PER_CLASS:
            break

        while (
            folder / f"image_{next_number:04d}.jpg"
        ).exists():
            next_number += 1

        destination = folder / f"image_{next_number:04d}.jpg"

        if download_image(url, destination):

            count += 1
            next_number += 1

            print(
                f"Downloaded {count}/{IMAGES_PER_CLASS}"
            )

        time.sleep(1)

    print("\nCompleted:", name)
    print(
        f"Valid images: {count}/{IMAGES_PER_CLASS}"
    )

    if count < IMAGES_PER_CLASS:
        print(
            "WARNING: Not enough images in the selected "
            "Wikimedia category."
        )


# --------------------------------------------------
# MAIN FUNCTION
# --------------------------------------------------

def main():

    print("\n" + "=" * 55)
    print("             LANDMARKVISION AI")
    print("          WIKIMEDIA IMAGE DOWNLOADER")
    print("=" * 55)

    # Correct email validation
    if (
        CONTACT_EMAIL == "your_email@example.com"
        or "@" not in CONTACT_EMAIL
    ):

        raise ValueError(
            "Please enter your actual email address "
            "in the CONTACT_EMAIL variable at the top."
        )

    for name, category in WIKIMEDIA_CATEGORIES.items():

        download_landmark(
            name,
            category
        )

    print("\n" + "=" * 55)
    print("ALL LANDMARK DOWNLOADS COMPLETED!")
    print("=" * 55)


if __name__ == "__main__":
    main()
