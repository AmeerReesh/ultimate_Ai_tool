import os
import re
import time
from io import BytesIO
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import requests
from PIL import Image, ImageChops
from dotenv import load_dotenv
from google import genai


# =========================
# CONFIG
# =========================
INPUT_FILE = r"C:\Users\Ameer\Desktop\My Projects\12       Spiky\hamburger bros\claid-batch\hamburgerPros product images -AI workflow with Claid Ai - Cleaned.xlsx"
OUTPUT_FILE = r"C:\Users\Ameer\Desktop\My Projects\12       Spiky\hamburger bros\claid-batch\hamburgerPros GEMINI - SQUARE EXTEND SAME SCENE.xlsx"

TARGET_EXCEL_ROW = 33  # <-- change to 33 / 58 / any row
IMAGE_COL = "Image Src"
TITLE_COL_CANDIDATES = ["Title", "Product Title", "Name"]

OUTPUT_DIR = Path("gemini_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_IMAGE = "gemini-2.5-flash-image"
TIMEOUT_SECS = 60
MAX_RETRIES = 5

# Square behavior
MARGIN_RATIO = 0.06  # shrink image slightly to give room to paint (6%)
FILL_COLOR = (255, 0, 255)  # MAGENTA marker (#FF00FF)

# Bar trimming (black/white)
BAR_SAMPLE_STRIDE = 8
BAR_STD_MAX = 10
BLACK_MEAN_MAX = 18
WHITE_MEAN_MIN = 245
MAX_BAR_FRACTION = 0.35

# Output columns
LOCAL_PATH_COL = "Gemini Output Local Path"
SKIP_COL = "Skipped? / Why"


# =========================
# HELPERS
# =========================
def is_http_url(s: str) -> bool:
    return s.startswith("http://") or s.startswith("https://")


def head_content_type(url: str) -> Optional[str]:
    try:
        r = requests.head(url, allow_redirects=True, timeout=TIMEOUT_SECS)
        return (r.headers.get("Content-Type") or "").lower().strip() or None
    except Exception:
        return None


def download_image(url: str) -> Image.Image:
    r = requests.get(url, timeout=TIMEOUT_SECS)
    r.raise_for_status()
    img = Image.open(BytesIO(r.content))
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")
    return img


def is_image_url(url: str) -> Tuple[bool, str]:
    if not url or str(url).lower() in ("nan", "none"):
        return False, "Empty URL"
    if not is_http_url(url):
        return False, "Not an http(s) URL"

    ct = head_content_type(url)
    if ct and ct.startswith("image/"):
        return True, f"HEAD content-type ok: {ct}"

    # Fallback: try to open
    try:
        _ = download_image(url)
        return True, "PIL can open"
    except Exception as e:
        return False, f"Not an image / cannot open: {e}"


def parse_retry_delay_seconds(err_text: str) -> Optional[int]:
    m = re.search(r"retryDelay['\"]?\s*:\s*['\"](\d+)s['\"]", err_text)
    return int(m.group(1)) if m else None


def to_pil_image(obj) -> Image.Image:
    if isinstance(obj, Image.Image):
        return obj
    if hasattr(obj, "data"):
        data = getattr(obj, "data", None)
        if isinstance(data, (bytes, bytearray)):
            return Image.open(BytesIO(bytes(data))).convert("RGB")
        if isinstance(data, memoryview):
            return Image.open(BytesIO(data.tobytes())).convert("RGB")
    if hasattr(obj, "inline_data"):
        return to_pil_image(getattr(obj, "inline_data"))
    raise TypeError(f"Could not convert to PIL image: {type(obj)}")


def gemini_generate_image(client, prompt: str, image: Image.Image) -> Image.Image:
    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = client.models.generate_content(
                model=MODEL_IMAGE,
                contents=[prompt, image.convert("RGB")],
            )

            parts = getattr(resp, "parts", None)
            if not parts:
                candidates = getattr(resp, "candidates", None) or []
                if candidates:
                    content = getattr(candidates[0], "content", None)
                    parts = getattr(content, "parts", None) if content else None
            parts = parts or []

            for p in parts:
                inline = getattr(p, "inline_data", None)
                if inline is not None:
                    return to_pil_image(inline)

                if hasattr(p, "as_image"):
                    try:
                        return to_pil_image(p.as_image())
                    except Exception:
                        pass

            raise RuntimeError("Gemini returned no image.")
        except Exception as e:
            last_err = e
            err_text = str(e)
            is_quota = ("QuotaFailure" in err_text) or ("RESOURCE_EXHAUSTED" in err_text) or ("429" in err_text)
            if not is_quota or attempt == MAX_RETRIES:
                raise
            delay = parse_retry_delay_seconds(err_text) or (2 ** (attempt - 1))
            print(f"[Retry {attempt}/{MAX_RETRIES}] rate/quota, waiting {delay}s...")
            time.sleep(delay)
    raise RuntimeError(f"Image generation failed: {last_err}")


# =========================
# BAR CROPPING
# =========================
def _row_stats(rgb: Image.Image, y: int) -> Tuple[float, float]:
    w, _ = rgb.size
    pixels = [rgb.getpixel((x, y)) for x in range(0, w, BAR_SAMPLE_STRIDE)]
    vals = [(p[0] + p[1] + p[2]) / 3.0 for p in pixels]
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / len(vals)
    return mean, var ** 0.5


def _col_stats(rgb: Image.Image, x: int) -> Tuple[float, float]:
    w, h = rgb.size
    pixels = [rgb.getpixel((x, y)) for y in range(0, h, BAR_SAMPLE_STRIDE)]
    vals = [(p[0] + p[1] + p[2]) / 3.0 for p in pixels]
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / len(vals)
    return mean, var ** 0.5


def _is_solid_bar(mean: float, std: float) -> bool:
    is_black = mean <= BLACK_MEAN_MAX and std <= BAR_STD_MAX
    is_white = mean >= WHITE_MEAN_MIN and std <= BAR_STD_MAX
    return is_black or is_white


def crop_letterbox_bars(img: Image.Image) -> Tuple[Image.Image, bool]:
    rgb = img.convert("RGB")
    w, h = rgb.size
    max_top = int(h * MAX_BAR_FRACTION)
    max_side = int(w * MAX_BAR_FRACTION)

    top = 0
    for y in range(0, max_top):
        mean, std = _row_stats(rgb, y)
        if _is_solid_bar(mean, std):
            top += 1
        else:
            break

    bottom = 0
    for y in range(h - 1, h - 1 - max_top, -1):
        mean, std = _row_stats(rgb, y)
        if _is_solid_bar(mean, std):
            bottom += 1
        else:
            break

    left = 0
    for x in range(0, max_side):
        mean, std = _col_stats(rgb, x)
        if _is_solid_bar(mean, std):
            left += 1
        else:
            break

    right = 0
    for x in range(w - 1, w - 1 - max_side, -1):
        mean, std = _col_stats(rgb, x)
        if _is_solid_bar(mean, std):
            right += 1
        else:
            break

    changed = any(v > 0 for v in [top, bottom, left, right])
    if not changed:
        return img, False

    crop_box = (left, top, w - right, h - bottom)
    if crop_box[2] <= crop_box[0] + 10 or crop_box[3] <= crop_box[1] + 10:
        return img, False

    return rgb.crop(crop_box), True


# =========================
# SQUARE EXTEND SAME SCENE
# =========================
def make_square_marker_canvas(img: Image.Image, margin_ratio: float) -> Image.Image:
    """
    Create square canvas filled with MAGENTA marker.
    Center the image, scaled down a bit to create paintable area.
    """
    src = img.convert("RGB")
    w, h = src.size
    side = max(w, h)

    # scale down slightly to leave margin for the model to paint
    target_max = int(side * (1.0 - 2.0 * margin_ratio))
    scale = target_max / float(max(w, h))
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    resized = src.resize((new_w, new_h), Image.LANCZOS)

    canvas = Image.new("RGB", (side, side), FILL_COLOR)
    x = (side - new_w) // 2
    y = (side - new_h) // 2
    canvas.paste(resized, (x, y))
    return canvas


def square_extend_same_scene(client, img: Image.Image, product_title: str = "") -> Image.Image:
    """
    1) Remove letterbox bars if exist
    2) Put image centered in square canvas with MAGENTA around
    3) Ask Gemini to replace ONLY MAGENTA with continuation of scene
    """
    base, _ = crop_letterbox_bars(img)

    # If already square, do nothing (save points)
    w, h = base.size
    if w == h:
        return base.convert("RGB")

    marker = make_square_marker_canvas(base, MARGIN_RATIO)

    prompt = f"""
You are doing OUTPAINT / EXPAND CANVAS.

You will receive a square image where the CENTRAL area is a real photo,
and the surrounding area is a SOLID MAGENTA color (#FF00FF).

TASK:
- Replace ONLY the magenta (#FF00FF) areas with a seamless continuation of the same scene.
- It must look like the original photo was always wider/taller (same room, same wall, same floor, same lighting).
- Do NOT blur. Do NOT add black/white bars. Do NOT letterbox.
- Do NOT change ANY pixel of the non-magenta area (keep the central photo exactly unchanged).
- Keep a premium photorealistic look.

No text, no watermark, no people, no hands.

Context: product_title="{product_title}"
Output must remain SQUARE 1:1 fully filled edge-to-edge.
""".strip()

    out = gemini_generate_image(client, prompt, marker).convert("RGB")

    # Safety: if model still added bars, crop them
    out2, changed = crop_letterbox_bars(out)
    return out2 if changed else out


# =========================
# MAIN (single row test)
# =========================
def main():
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("Missing GEMINI_API_KEY in .env")

    df = pd.read_excel(INPUT_FILE)
    for col in [LOCAL_PATH_COL, SKIP_COL]:
        if col not in df.columns:
            df[col] = ""

    title_col = next((c for c in TITLE_COL_CANDIDATES if c in df.columns), None)
    idx = TARGET_EXCEL_ROW - 2
    if idx < 0 or idx >= len(df):
        raise RuntimeError(f"Row {TARGET_EXCEL_ROW} out of range")

    url = str(df.iloc[idx][IMAGE_COL]).strip()
    title = str(df.iloc[idx][title_col]).strip() if title_col else ""

    print("Row:", TARGET_EXCEL_ROW)
    print("Title:", title)
    print("URL:", url)

    ok, why = is_image_url(url)
    if not ok:
        print("SKIP:", why)
        df.at[idx, SKIP_COL] = f"SKIP: {why}"
        df.to_excel(OUTPUT_FILE, index=False)
        print("Saved:", OUTPUT_FILE)
        return

    print("Downloading image...")
    img = download_image(url).convert("RGB")

    client = genai.Client(api_key=api_key)

    print("Square extending same scene (no blur)...")
    final_img = square_extend_same_scene(client, img, title)

    out_path = OUTPUT_DIR / f"row_{TARGET_EXCEL_ROW}_square_extend_scene.png"
    final_img.save(out_path)

    df.at[idx, LOCAL_PATH_COL] = str(out_path.resolve())
    df.at[idx, SKIP_COL] = ""
    df.to_excel(OUTPUT_FILE, index=False)

    print("Saved image:", out_path.resolve())
    print("Saved excel:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
