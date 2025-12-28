import os
import re
import time
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests
from PIL import Image
from dotenv import load_dotenv

from google import genai


# =========================
# CONFIG
# =========================

INPUT_FILE = r"C:\Users\Ameer\Desktop\My Projects\12       Spiky\hamburger bros\claid-batch\hamburgerPros product images -AI workflow with Claid Ai - Cleaned.xlsx"
OUTPUT_FILE = r"C:\Users\Ameer\Desktop\My Projects\12       Spiky\hamburger bros\claid-batch\hamburgerPros GEMINI BG Scene TEST - OUTPUT.xlsx"

IMAGE_COL = "Image Src"
OUTPUT_COL = "gemini_output_local_path"
TARGET_EXCEL_ROW = 11  # Excel row number (Row 1 header, Row 2 = df index 0)

# IMPORTANT: use the stable image model name (Nano Banana)
GEMINI_MODEL = "gemini-2.5-flash-image"

OUTPUT_IMAGES_DIR = Path("gemini_outputs")


# =========================
# PROMPTS
# =========================

SCENE_PROMPT = (
    "Edit the provided product photo.\n"
    "1) Remove the background completely.\n"
    "2) Place the product into a professional lifestyle furniture scene: "
    "modern living room interior, soft natural daylight, light wooden floor, "
    "warm neutral walls, minimalistic premium interior styling, "
    "high-end e-commerce catalog photo.\n\n"
    "STRICT RULES:\n"
    "- Keep the product exactly the same (shape, proportions, colors, materials, branding).\n"
    "- Do not add any text, watermark, logo, people, hands, or extra objects.\n"
    "- No cartoon/illustration; must be photorealistic.\n"
    "- Avoid low quality, pixelation, artifacts.\n"
)

WHITE_BG_PROMPT = (
    "Edit the provided product photo.\n"
    "1) Remove the background completely.\n"
    "2) Place the product centered on a pure white (#FFFFFF) background.\n"
    "3) Add a subtle realistic shadow under the product.\n\n"
    "STRICT RULES:\n"
    "- Keep the product exactly the same (shape, proportions, colors, materials, branding).\n"
    "- Do not add any text, watermark, logo, people, hands, or extra objects.\n"
    "- Must be photorealistic.\n"
)


# =========================
# HELPERS
# =========================

def download_image(url: str) -> Image.Image:
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    img = Image.open(BytesIO(resp.content))
    # Convert to RGB to reduce edge-case issues
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")
    return img


def _parse_retry_delay_seconds(err_text: str) -> int | None:
    """
    Tries to parse 'retryDelay': '23s' (or similar) from error text.
    """
    m = re.search(r"retryDelay['\"]?\s*:\s*['\"](\d+)s['\"]", err_text)
    if m:
        return int(m.group(1))
    # Sometimes it appears as retryDelay\":\"23s\"
    m = re.search(r"retryDelay\\?\"\\?s*:\\?\"(\d+)s\\?\"", err_text)
    if m:
        return int(m.group(1))
    return None


def call_gemini_edit(image: Image.Image, prompt: str, max_retries: int = 5) -> Image.Image:
    """
    Gemini image editing = send [prompt + image], extract returned image from response.parts.

    Adds retry/backoff for temporary quota/rate errors.
    If you're on free-tier and you hit the DAILY cap, retries won't help — you'll need billing or a new quota.
    """
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY. Put it in .env or environment variables.")

    client = genai.Client(api_key=api_key)

    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=[prompt, image],
            )

            for part in getattr(response, "parts", []) or []:
                if getattr(part, "inline_data", None) is not None:
                    return part.as_image()

            raise RuntimeError("Gemini returned no image in response.parts (no inline_data).")

        except Exception as e:
            last_err = e
            err_text = str(e)

            # Detect quota/rate limit patterns
            is_quota = ("QuotaFailure" in err_text) or ("rate limits" in err_text.lower()) or ("RESOURCE_EXHAUSTED" in err_text) or ("429" in err_text)

            if not is_quota or attempt == max_retries:
                raise

            delay = _parse_retry_delay_seconds(err_text)
            if delay is None:
                # Simple exponential backoff (1,2,4,8,16)
                delay = 2 ** (attempt - 1)

            print(f"[Retry {attempt}/{max_retries}] Quota/Rate limit. Retrying after a short delay...")
            time.sleep(delay)

    raise RuntimeError(f"Failed after retries. Last error: {last_err}")


def main():
    OUTPUT_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_excel(INPUT_FILE)

    if OUTPUT_COL not in df.columns:
        df[OUTPUT_COL] = ""

    idx = TARGET_EXCEL_ROW - 2
    if idx < 0 or idx >= len(df):
        raise RuntimeError(f"TARGET_EXCEL_ROW {TARGET_EXCEL_ROW} is out of range for this sheet.")

    image_url = str(df.iloc[idx][IMAGE_COL]).strip()

    print("Testing Excel row:", TARGET_EXCEL_ROW)
    print("Image URL:", image_url)

    if not image_url or image_url.lower() in ("nan", "none"):
        raise RuntimeError(f"No valid URL found in row {TARGET_EXCEL_ROW}, column '{IMAGE_COL}'.")

    # Start with SCENE. If you want simpler test: switch to WHITE_BG_PROMPT
    prompt = SCENE_PROMPT

    print("Downloading source image...")
    src_img = download_image(image_url)

    print("Calling Gemini edit...")
    out_img = call_gemini_edit(src_img, prompt, max_retries=5)

    out_path = OUTPUT_IMAGES_DIR / f"row_{TARGET_EXCEL_ROW}_gemini.png"
    out_img.save(out_path)

    df.at[idx, OUTPUT_COL] = str(out_path.resolve())
    df.to_excel(OUTPUT_FILE, index=False)

    print("Saved local image:", out_path.resolve())
    print("Saved output Excel:", OUTPUT_FILE)
    print("\nNOTE: Step 1 saves LOCAL paths. Next step will upload to Shopify Files and write a public URL.")


if __name__ == "__main__":
    main()
