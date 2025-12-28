import os
import re
import time
from io import BytesIO
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import requests
import cv2
from PIL import Image, ImageChops
from dotenv import load_dotenv
from google import genai


# =========================
# CONFIG
# =========================
INPUT_FILE = r"C:\Users\Ameer\Desktop\My Projects\12       Spiky\hamburger bros\claid-batch\hamburgerPros product images -AI workflow with Claid Ai - Cleaned.xlsx"
OUTPUT_FILE = r"C:\Users\Ameer\Desktop\My Projects\12       Spiky\hamburger bros\claid-batch\hamburgerPros GEMINI - REPLACE SCENE SQUARE.xlsx"

TARGET_EXCEL_ROW = 58          # <-- change to 33 / 58 etc.
IMAGE_COL = "Image Src"
TITLE_COL_CANDIDATES = ["Title", "Product Title", "Name"]

MODEL_IMAGE = "gemini-2.5-flash-image"
TIMEOUT_SECS = 60
MAX_RETRIES = 5

OUTPUT_DIR = Path("gemini_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Square output size: keep native max dim (often 2048). You can force 2048 if you want.
FORCE_SIDE: Optional[int] = None  # e.g. 2048

# Marker color for "areas to be generated"
FILL_COLOR = (255, 0, 255)  # MAGENTA (#FF00FF)

# Product preservation controls
MARGIN_RATIO = 0.06         # scale product slightly down to create breathing space
MASK_ERODE_PX = 2           # shrink mask a bit to avoid keeping background edges
MASK_FEATHER_PX = 6         # soften edges for nicer blend

# Skip-saving columns
LOCAL_PATH_COL = "Gemini Output Local Path"
SKIP_COL = "Skipped? / Why"


# =========================
# URL + IMAGE IO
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

    try:
        _ = download_image(url)
        return True, "PIL can open"
    except Exception as e:
        return False, f"Not an image / cannot open: {e}"


# =========================
# GEMINI HELPERS
# =========================
def parse_retry_delay_seconds(err_text: str) -> Optional[int]:
    m = re.search(r"retryDelay['\"]?\s*:\s*['\"](\d+)s['\"]", err_text)
    return int(m.group(1)) if m else None


def to_pil_image(obj) -> Image.Image:
    # Many responses expose bytes via .data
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
# PRODUCT SEGMENTATION (GrabCut)
# =========================
def grabcut_foreground_mask(pil_img: Image.Image) -> np.ndarray:
    """
    Returns mask uint8 shape (H,W) values 0..255 where 255=foreground (product).
    """
    img_rgb = pil_img.convert("RGB")
    img = cv2.cvtColor(np.array(img_rgb), cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]

    # GrabCut init rectangle - tuned for "product centered" images
    rect = (int(w * 0.04), int(h * 0.12), int(w * 0.92), int(h * 0.82))

    mask = np.zeros((h, w), np.uint8)
    bgModel = np.zeros((1, 65), np.float64)
    fgModel = np.zeros((1, 65), np.float64)

    cv2.grabCut(img, mask, rect, bgModel, fgModel, 5, cv2.GC_INIT_WITH_RECT)

    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype("uint8")

    # Clean up mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Optional slight shrink to avoid keeping background edges
    if MASK_ERODE_PX > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MASK_ERODE_PX * 2 + 1, MASK_ERODE_PX * 2 + 1))
        fg = cv2.erode(fg, k, iterations=1)

    # Convert to 0..255 and feather later
    return (fg * 255).astype("uint8")


def feather_mask(mask_255: np.ndarray, feather_px: int) -> Image.Image:
    m = mask_255.copy()
    if feather_px > 0:
        m = cv2.GaussianBlur(m, (0, 0), sigmaX=feather_px, sigmaY=feather_px)
    return Image.fromarray(m, mode="L")


# =========================
# CANVAS BUILDING
# =========================
def make_square_marker_canvas_keep_product(img: Image.Image, mask_l: Image.Image, side: int) -> Tuple[Image.Image, Image.Image]:
    """
    Make square RGB canvas filled with magenta.
    Paste product (from img) on center, slightly scaled down, using mask.
    Returns (canvas_rgb, placed_product_mask_L) aligned to canvas.
    """
    src = img.convert("RGB")
    w, h = src.size

    # Scale product image down slightly to allow scene breathing space
    target_max = int(side * (1.0 - 2.0 * MARGIN_RATIO))
    scale = target_max / float(max(w, h))
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    src_resized = src.resize((new_w, new_h), Image.LANCZOS)
    mask_resized = mask_l.resize((new_w, new_h), Image.LANCZOS)

    canvas = Image.new("RGB", (side, side), FILL_COLOR)
    placed_mask = Image.new("L", (side, side), 0)

    x = (side - new_w) // 2
    y = (side - new_h) // 2

    canvas.paste(src_resized, (x, y), mask_resized)
    placed_mask.paste(mask_resized, (x, y))

    return canvas, placed_mask


# =========================
# MAIN EDIT: replace scene, keep product
# =========================
def replace_background_with_premium_scene(client, original_img: Image.Image, product_title: str = "") -> Image.Image:
    """
    Build magenta background everywhere except product.
    Ask Gemini to generate a new premium scene ONLY where magenta exists.
    Then hard-enforce product preservation by compositing original product back.
    """
    src = original_img.convert("RGB")
    w, h = src.size

    side = FORCE_SIDE or max(w, h)
    if side < 512:
        side = 512

    # Segment product on original image
    raw_mask_255 = grabcut_foreground_mask(src)
    # sanity check: if mask is too small/large, fallback to center rectangle mask
    coverage = raw_mask_255.mean() / 255.0
    if coverage < 0.05 or coverage > 0.90:
        print(f"[Mask] coverage looks off ({coverage:.2f}). Using safer fallback mask.")
        raw_mask_255 = np.zeros((h, w), dtype="uint8")
        cv2.rectangle(raw_mask_255, (int(w*0.10), int(h*0.15)), (int(w*0.90), int(h*0.92)), 255, -1)

    mask_l = feather_mask(raw_mask_255, MASK_FEATHER_PX)

    # Build square canvas: product kept, everything else magenta
    marker_canvas, placed_mask = make_square_marker_canvas_keep_product(src, mask_l, side)

    prompt = f"""
You are doing BACKGROUND REPLACEMENT + OUTPAINT.

You will receive a square image where:
- The PRODUCT pixels are real and must remain unchanged.
- Everything else is SOLID MAGENTA (#FF00FF) and must be generated.

TASK:
- Replace ONLY the magenta (#FF00FF) areas with a premium lifestyle scene that fits the product.
- The new scene should look realistic and high-end, like an e-commerce catalog hero shot.
- Keep lighting natural, neutral palette, modern minimal interior.
- Create a realistic floor/wall/background and a natural contact shadow that matches the product placement.
- Do NOT add people, hands, text, logos, watermarks.
- Do NOT create black/white bars. Must fill edge-to-edge.
- Do NOT modify any non-magenta pixel (the product).

Product title/context: "{product_title}"
Output must remain SQUARE 1:1.
""".strip()

    gen = gemini_generate_image(client, prompt, marker_canvas).convert("RGB")

    # HARD ENFORCE: composite original product back over the generated background
    # (prevents Gemini from altering product details)
    # We need the original product image aligned to the same square placement:
    original_on_square, _ = make_square_marker_canvas_keep_product(src, mask_l, side)
    # original_on_square currently has magenta background; we want just product pixels from it.
    final = Image.composite(original_on_square, gen, placed_mask)

    return final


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

    print("Replacing background with premium scene + square 1:1 (keeping product)...")
    final_img = replace_background_with_premium_scene(client, img, title)

    out_path = OUTPUT_DIR / f"row_{TARGET_EXCEL_ROW}_REPLACE_SCENE_square.png"
    final_img.save(out_path)

    df.at[idx, LOCAL_PATH_COL] = str(out_path.resolve())
    df.at[idx, SKIP_COL] = ""
    df.to_excel(OUTPUT_FILE, index=False)

    print("Saved image:", out_path.resolve())
    print("Saved excel:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
