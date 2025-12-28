import os
import re
import json
import time
import base64
from io import BytesIO
from pathlib import Path
from typing import Optional, Tuple, Dict, Any

import pandas as pd
import requests
from PIL import Image, ImageOps, ImageFilter, ImageChops
from dotenv import load_dotenv
from google import genai


# =========================
# CONFIG
# =========================
INPUT_FILE = r"C:\Users\Ameer\Desktop\My Projects\12       Spiky\hamburger bros\claid-batch\hamburgerPros product images -AI workflow with Claid Ai - Cleaned.xlsx"
OUTPUT_FILE = r"C:\Users\Ameer\Desktop\My Projects\12       Spiky\hamburger bros\claid-batch\hamburgerPros GEMINI - COMBINED QA+EDIT+SQUARE.xlsx"

TARGET_EXCEL_ROW = 58  # <-- change to 33 / 58 / any row you want to test

IMAGE_COL = "Image Src"
TITLE_COL_CANDIDATES = ["Title", "Product Title", "Name"]

# Output columns (written back to Excel)
DECISION_COL = "Gemini Action"
REASON_COL = "Gemini Reason"
CONF_COL = "Gemini Confidence"
SCENE_COL = "Gemini Scene Suggestion"
LOCAL_PATH_COL = "Gemini Output Local Path"
SKIP_COL = "Skipped? / Why"
SQUARE_COL = "Square Fix Applied?"

OUTPUT_DIR = Path("gemini_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Models
TEXT_MODEL = "gemini-2.5-flash"
IMAGE_MODEL = "gemini-2.5-flash-image"

# Retries / timeouts
TIMEOUT_SECS = 60
MAX_RETRIES = 5
CONFIDENCE_THRESHOLD = 0.70

# (Optional) resize before sending to Gemini to reduce cost / prevent very large inputs
# Set to None to disable. Recommended 1536-2048.
MODEL_MAX_SIDE = 1536

# Final output size (optional). If None, keep original side.
FINAL_SQUARE_SIZE = 1024  # set None if you want to keep the original side

# Square outpaint behavior:
# We will create a square canvas, scale down the original a bit, and ask Gemini to fill around.
OUTPAINT_MARGIN_RATIO = 0.08  # 8% inner margin (product gets slightly smaller, gives room to outpaint)
FILL_COLOR = (255, 0, 255)    # MAGENTA marker (#FF00FF)
MAGENTA_TOLERANCE = 12        # how strict we are when detecting leftover magenta

# Letterbox / bar removal
BAR_SAMPLE_STRIDE = 8
BAR_STD_MAX = 10
BLACK_MEAN_MAX = 18
WHITE_MEAN_MIN = 245
MAX_BAR_FRACTION = 0.35  # conservative

# White margin trim (optional, conservative)
TRIM_WHITE_MARGINS_THRESHOLD = 10
TRIM_WHITE_MIN_FRACTION = 0.06

# Absolute last resort fallback blur fill (only if outpaint fails)
BLUR_RADIUS_MIN = 10
BLUR_RADIUS_DIV = 55


# =========================
# PROMPTS
# =========================
ANALYZE_PROMPT_TEMPLATE = """
You are a strict e-commerce image QA assistant.

Input:
- product_title: {product_title}
- an image

Goal:
Decide whether to KEEP the image as-is, or EDIT it.

Rules (very important):
- If the background already looks premium and correct for e-commerce (clean lifestyle scene OR clean studio)
  AND the product is clearly visible and not visually damaged by background artifacts, choose KEEP.
- If the background is pure white (studio), choose EDIT_REPLACE_BG (we want a premium relevant lifestyle background).
- If the background is messy/ugly/cluttered/distracting/low-quality OR looks like a noisy showroom, choose EDIT_REPLACE_BG.
- If the background overlaps the product badly, or there are artifacts/halo/noise on the product edges, choose EDIT_FIX_PRODUCT_EXTRACTION.
- Be conservative: choose KEEP unless editing is clearly required.

Output ONLY JSON (no extra text), schema:
{{
  "action": "KEEP" | "EDIT_REPLACE_BG" | "EDIT_FIX_PRODUCT_EXTRACTION",
  "confidence": 0.0-1.0,
  "reason": "short reason",
  "scene_suggestion": "one short sentence for a premium relevant background (based on product_title)",
  "notes_for_edit": "short instruction if needed"
}}
""".strip()


EDIT_PROMPT_TEMPLATE = """
Edit the provided product photo.

ABSOLUTE REQUIREMENTS:
- Output must be a SQUARE 1:1 image.
- Fill edge-to-edge. NO black/white bars. NO letterboxing.
- Do NOT crop the product; keep it fully visible with comfortable margins.
- Keep the product EXACTLY the same (shape, proportions, colors, materials, branding, logos, text).
- Do NOT add/remove any parts of the product.
- Do NOT add any text, watermark, logo, people, hands.

TASK:
1) Extract the product cleanly (perfect edges, no leftover background artifacts).
2) Place it into this premium background scene (minimal, non-distracting):
{scene_suggestion}

STYLE:
- Photorealistic, premium e-commerce catalog quality.
- Natural lighting consistent with the scene.
- Subtle realistic shadow.

Product title (context): {product_title}
Extra notes: {notes_for_edit}
""".strip()


OUTPAINT_MAGENTA_PROMPT_TEMPLATE = """
You are doing OUTPAINT / EXPAND CANVAS.

You will receive a square image where the CENTRAL area is a real photo,
and the surrounding area is a SOLID MAGENTA color (#FF00FF).

TASK:
- Replace ONLY the magenta (#FF00FF) areas with a seamless continuation of the same scene.
- It must look like the original photo was always wider/taller (same room, same wall, same floor, same lighting).
- Do NOT blur. Do NOT add black/white bars. Do NOT letterbox.
- Do NOT change ANY pixel of the non-magenta area (keep the central photo exactly unchanged).
- Keep a premium photorealistic look.
- Output must remain SQUARE 1:1 fully filled edge-to-edge.

No text, no watermark, no people, no hands.

Context: product_title="{product_title}"
""".strip()


# =========================
# URL / IMAGE VALIDATION
# =========================
def is_http_url(s: str) -> bool:
    return s.startswith("http://") or s.startswith("https://")


def head_content_type(url: str) -> Optional[str]:
    try:
        r = requests.head(url, allow_redirects=True, timeout=TIMEOUT_SECS)
        ct = r.headers.get("Content-Type", "")
        return ct.lower().strip() if ct else None
    except Exception:
        return None


def get_content_type(url: str) -> Optional[str]:
    try:
        r = requests.get(url, stream=True, allow_redirects=True, timeout=TIMEOUT_SECS)
        r.raise_for_status()
        ct = r.headers.get("Content-Type", "")
        return ct.lower().strip() if ct else None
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
        return True, f"HEAD Content-Type ok: {ct}"

    ct2 = get_content_type(url)
    if ct2 and ct2.startswith("image/"):
        return True, f"GET Content-Type ok: {ct2}"

    try:
        _ = download_image(url)
        return True, "PIL could open content as image"
    except Exception as e:
        return False, f"Not an image / cannot open: {e}"


# =========================
# GEMINI HELPERS
# =========================
def _maybe_base64_to_bytes(s: str) -> Optional[bytes]:
    if not s:
        return None
    if s.startswith("data:"):
        s = s.split(",", 1)[-1]
    try:
        return base64.b64decode(s)
    except Exception:
        return None


def to_pil_image(obj) -> Image.Image:
    if isinstance(obj, Image.Image):
        return obj

    if hasattr(obj, "data"):
        data = getattr(obj, "data", None)
        if isinstance(data, (bytes, bytearray)):
            im = Image.open(BytesIO(bytes(data)))
            return im.convert("RGB") if im.mode not in ("RGB", "RGBA") else im
        if isinstance(data, memoryview):
            im = Image.open(BytesIO(data.tobytes()))
            return im.convert("RGB") if im.mode not in ("RGB", "RGBA") else im
        if isinstance(data, str):
            b = _maybe_base64_to_bytes(data)
            if b:
                im = Image.open(BytesIO(b))
                return im.convert("RGB") if im.mode not in ("RGB", "RGBA") else im

    if hasattr(obj, "inline_data"):
        return to_pil_image(getattr(obj, "inline_data"))

    raise TypeError(f"Could not convert object to PIL image: {type(obj)}")


def extract_text_response(resp) -> str:
    txt = getattr(resp, "text", None)
    if txt:
        return txt
    parts = getattr(resp, "parts", None) or []
    out = []
    for p in parts:
        t = getattr(p, "text", None)
        if t:
            out.append(t)
    return "\n".join(out).strip()


def extract_json_from_text(text: str) -> dict:
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        raise RuntimeError(f"Could not find JSON in model response: {text[:300]}")
    return json.loads(m.group(0))


def parse_retry_delay_seconds(err_text: str) -> Optional[int]:
    m = re.search(r"retryDelay['\"]?\s*:\s*['\"](\d+)s['\"]", err_text)
    return int(m.group(1)) if m else None


def _is_quota_error(err_text: str) -> bool:
    return ("QuotaFailure" in err_text) or ("RESOURCE_EXHAUSTED" in err_text) or ("429" in err_text)


def gemini_analyze_decision(client, image: Image.Image, product_title: str) -> dict:
    prompt = ANALYZE_PROMPT_TEMPLATE.format(product_title=product_title or "")
    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = client.models.generate_content(
                model=TEXT_MODEL,
                contents=[prompt, image],
            )
            text = extract_text_response(resp)
            return extract_json_from_text(text)
        except Exception as e:
            last_err = e
            err_text = str(e)
            if (not _is_quota_error(err_text)) or attempt == MAX_RETRIES:
                raise
            delay = parse_retry_delay_seconds(err_text) or (2 ** (attempt - 1))
            print(f"[Retry {attempt}/{MAX_RETRIES}] analyze quota/rate, waiting {delay}s...")
            time.sleep(delay)
    raise RuntimeError(f"Analyze failed: {last_err}")


def gemini_image_generate_from_prompt_and_image(client, prompt: str, image: Image.Image) -> Image.Image:
    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = client.models.generate_content(
                model=IMAGE_MODEL,
                contents=[prompt, image],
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

            raise RuntimeError("Gemini returned no image (no inline_data).")
        except Exception as e:
            last_err = e
            err_text = str(e)
            if (not _is_quota_error(err_text)) or attempt == MAX_RETRIES:
                raise
            delay = parse_retry_delay_seconds(err_text) or (2 ** (attempt - 1))
            print(f"[Retry {attempt}/{MAX_RETRIES}] image quota/rate, waiting {delay}s...")
            time.sleep(delay)

    raise RuntimeError(f"Image generation failed: {last_err}")


def gemini_edit_image(client, image: Image.Image, product_title: str, scene_suggestion: str, notes_for_edit: str) -> Image.Image:
    prompt = EDIT_PROMPT_TEMPLATE.format(
        product_title=product_title or "",
        scene_suggestion=scene_suggestion or "a premium modern interior relevant to the product type",
        notes_for_edit=notes_for_edit or "",
    )
    return gemini_image_generate_from_prompt_and_image(client, prompt, image)


# =========================
# IMAGE UTILS: resize for model
# =========================
def resize_for_model(img: Image.Image, max_side: Optional[int]) -> Image.Image:
    if not max_side:
        return img
    w, h = img.size
    m = max(w, h)
    if m <= max_side:
        return img
    scale = max_side / float(m)
    nw = max(1, int(w * scale))
    nh = max(1, int(h * scale))
    return img.resize((nw, nh), Image.LANCZOS)


# =========================
# BAR CROPPING (black/white)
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
# WHITE MARGIN TRIM (optional)
# =========================
def try_trim_white_margins(img: Image.Image) -> Tuple[Image.Image, bool]:
    rgb = img.convert("RGB") if img.mode != "RGB" else img
    w, h = rgb.size

    bg = Image.new("RGB", (w, h), (255, 255, 255))
    diff = ImageChops.difference(rgb, bg).convert("L")
    diff = diff.point(lambda p: 0 if p < TRIM_WHITE_MARGINS_THRESHOLD else 255)
    bbox = diff.getbbox()
    if not bbox:
        return img, False

    left, top, right, bottom = bbox
    trim_l = left
    trim_r = w - right
    trim_t = top
    trim_b = h - bottom

    if (trim_l / w) < TRIM_WHITE_MIN_FRACTION and (trim_r / w) < TRIM_WHITE_MIN_FRACTION and \
       (trim_t / h) < TRIM_WHITE_MIN_FRACTION and (trim_b / h) < TRIM_WHITE_MIN_FRACTION:
        return img, False

    return img.crop(bbox), True


# =========================
# MAGENTA OUTPAINT SQUARE (best "no blur" method)
# =========================
def make_square_marker_canvas(img: Image.Image, margin_ratio: float) -> Image.Image:
    """
    Create square canvas filled with MAGENTA marker.
    Center the image, scaled down a bit to create paintable area.
    """
    src = img.convert("RGB")
    w, h = src.size
    side = max(w, h)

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


def magenta_leftover_fraction(img: Image.Image) -> float:
    """
    Detect how much magenta (#FF00FF) remains after outpaint.
    """
    rgb = img.convert("RGB")
    w, h = rgb.size
    pixels = rgb.load()
    tol = MAGENTA_TOLERANCE

    mag = 0
    total = w * h
    # stride for speed
    stride = 2 if max(w, h) <= 2048 else 3

    for y in range(0, h, stride):
        for x in range(0, w, stride):
            r, g, b = pixels[x, y]
            if abs(r - 255) <= tol and abs(g - 0) <= tol and abs(b - 255) <= tol:
                mag += 1

    sampled_total = ((h + stride - 1) // stride) * ((w + stride - 1) // stride)
    return mag / float(max(1, sampled_total))


def outpaint_square_same_scene_magenta(client, img: Image.Image, product_title: str) -> Image.Image:
    """
    - Remove bars
    - Optional trim white margins
    - If already square => return as-is (no extra points)
    - Else: create magenta square marker canvas and ask Gemini to fill only magenta as continuation of scene.
    """
    base = img.convert("RGB")
    base, _ = crop_letterbox_bars(base)
    base, _ = try_trim_white_margins(base)

    w, h = base.size
    if w == h:
        return base

    marker = make_square_marker_canvas(base, OUTPAINT_MARGIN_RATIO)
    marker_for_model = resize_for_model(marker, MODEL_MAX_SIDE)

    prompt = OUTPAINT_MAGENTA_PROMPT_TEMPLATE.format(product_title=product_title or "")
    out = gemini_image_generate_from_prompt_and_image(client, prompt, marker_for_model).convert("RGB")

    # If model returned smaller than marker (possible), fit to square (no crop, just resize)
    if out.size[0] != out.size[1]:
        side = max(out.size)
        out = ImageOps.fit(out, (side, side), method=Image.LANCZOS, centering=(0.5, 0.5))

    # If still has bars, crop them
    out2, changed = crop_letterbox_bars(out)
    if changed:
        # cropping bars may break square -> run one more outpaint pass to return to square
        out2 = outpaint_square_same_scene_magenta(client, out2, product_title)

    # If magenta remains (model didn't fully fill), treat as failure (caller may fallback)
    if magenta_leftover_fraction(out2) > 0.002:
        raise RuntimeError("Outpaint left magenta regions (not fully filled).")

    return out2


def fallback_square_blur_fill(img: Image.Image) -> Image.Image:
    """
    Last resort only. Produces a square with blurred background, no bars.
    """
    trimmed, _ = try_trim_white_margins(img.convert("RGB"))
    w, h = trimmed.size
    side = max(w, h)
    bg = ImageOps.fit(trimmed, (side, side), method=Image.LANCZOS, centering=(0.5, 0.5))
    blur_radius = max(BLUR_RADIUS_MIN, int(side / BLUR_RADIUS_DIV))
    bg = bg.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    canvas = bg.copy()
    x = (side - w) // 2
    y = (side - h) // 2
    canvas.paste(trimmed, (x, y))
    return canvas


def finalize_square_size(img: Image.Image) -> Image.Image:
    if FINAL_SQUARE_SIZE is None:
        return img
    return img.resize((FINAL_SQUARE_SIZE, FINAL_SQUARE_SIZE), Image.LANCZOS)


# =========================
# PIPELINE: decide -> edit/keep -> squareify (if needed)
# =========================
def normalize_src_for_decision(img: Image.Image) -> Image.Image:
    """
    Light normalization before analyze/edit.
    """
    base = img.convert("RGB")
    base, _ = crop_letterbox_bars(base)
    return resize_for_model(base, MODEL_MAX_SIDE)


def is_already_square_and_clean(img: Image.Image) -> bool:
    """
    If it's square AND no solid bars are detected, we consider it "already square & clean".
    """
    rgb = img.convert("RGB")
    w, h = rgb.size
    if w != h:
        return False
    _, changed = crop_letterbox_bars(rgb)
    return not changed


# =========================
# MAIN (single row test)
# =========================
def main():
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("Missing GEMINI_API_KEY in .env")

    df = pd.read_excel(INPUT_FILE)

    for col in [DECISION_COL, REASON_COL, CONF_COL, SCENE_COL, LOCAL_PATH_COL, SKIP_COL, SQUARE_COL]:
        if col not in df.columns:
            df[col] = ""

    title_col = next((c for c in TITLE_COL_CANDIDATES if c in df.columns), None)

    idx = TARGET_EXCEL_ROW - 2
    if idx < 0 or idx >= len(df):
        raise RuntimeError(f"Row {TARGET_EXCEL_ROW} out of range for this sheet.")

    image_url = str(df.iloc[idx][IMAGE_COL]).strip()
    product_title = str(df.iloc[idx][title_col]).strip() if title_col else ""

    print("Row:", TARGET_EXCEL_ROW)
    print("Title:", product_title)
    print("Image URL:", image_url)

    ok, why = is_image_url(image_url)
    if not ok:
        print("SKIP:", why)
        df.at[idx, SKIP_COL] = f"SKIP: {why}"
        df.at[idx, DECISION_COL] = "SKIP_NOT_IMAGE"
        df.to_excel(OUTPUT_FILE, index=False)
        print("Saved output Excel:", OUTPUT_FILE)
        return

    print("Downloading source image...")
    src_img = download_image(image_url).convert("RGB")

    client = genai.Client(api_key=api_key)

    # Analyze decision on a normalized copy (faster/cheaper)
    print("Analyzing with Gemini...")
    analyze_img = normalize_src_for_decision(src_img)
    decision = gemini_analyze_decision(client, analyze_img, product_title)

    action = (decision.get("action") or "KEEP").upper()
    confidence = float(decision.get("confidence") or 0.0)
    reason = decision.get("reason") or ""
    scene_suggestion = decision.get("scene_suggestion") or ""
    notes_for_edit = decision.get("notes_for_edit") or ""

    df.at[idx, DECISION_COL] = action
    df.at[idx, CONF_COL] = confidence
    df.at[idx, REASON_COL] = reason
    df.at[idx, SCENE_COL] = scene_suggestion
    df.at[idx, SKIP_COL] = ""

    print(f"Decision: {action} (confidence={confidence:.2f})")
    print("Reason:", reason)

    # If KEEP or low confidence: prefer to skip edits to save points.
    if action == "KEEP" or confidence < CONFIDENCE_THRESHOLD:
        # If already square and clean, do NOTHING (save points)
        if is_already_square_and_clean(src_img):
            print("KEEP + already square/clean => SKIP (saving points).")
            df.at[idx, SKIP_COL] = "SKIP: already square & clean (KEEP)"
            df.at[idx, SQUARE_COL] = "No (already square)"
            df.at[idx, LOCAL_PATH_COL] = ""
            df.to_excel(OUTPUT_FILE, index=False)
            print("Saved output Excel:", OUTPUT_FILE)
            return

        print("KEEP: no edit. Making square via MAGENTA outpaint (no blur)...")
        try:
            sq = outpaint_square_same_scene_magenta(client, src_img, product_title)
            sq = finalize_square_size(sq)
            df.at[idx, SQUARE_COL] = f"Yes (magenta outpaint, margin={OUTPAINT_MARGIN_RATIO:.2f})"
        except Exception as e:
            print("Magenta outpaint failed, fallback blur fill:", e)
            sq = finalize_square_size(fallback_square_blur_fill(src_img))
            df.at[idx, SQUARE_COL] = "Yes (fallback blur fill)"

        out_path = OUTPUT_DIR / f"row_{TARGET_EXCEL_ROW}_KEEP_square.png"
        sq.save(out_path)
        df.at[idx, LOCAL_PATH_COL] = str(out_path.resolve())
        df.to_excel(OUTPUT_FILE, index=False)

        print("Saved image:", out_path.resolve())
        print("Saved excel:", OUTPUT_FILE)
        return

    # Otherwise: EDIT first, then ensure square
    print("Editing with Gemini (replace bg / fix extraction)...")
    # send a resized copy for edit to reduce cost; output will be square anyway
    edit_in = resize_for_model(src_img, MODEL_MAX_SIDE)
    edited = gemini_edit_image(client, edit_in, product_title, scene_suggestion, notes_for_edit).convert("RGB")

    # remove any bars Gemini added
    edited2, _ = crop_letterbox_bars(edited)

    # If edited already square and clean, no need for outpaint
    if is_already_square_and_clean(edited2):
        final_img = finalize_square_size(edited2)
        df.at[idx, SQUARE_COL] = "No (already square after edit)"
    else:
        print("Square-fixing edited image via MAGENTA outpaint (no blur)...")
        try:
            sq = outpaint_square_same_scene_magenta(client, edited2, product_title)
            final_img = finalize_square_size(sq)
            df.at[idx, SQUARE_COL] = f"Yes (edit + magenta outpaint, margin={OUTPAINT_MARGIN_RATIO:.2f})"
        except Exception as e:
            print("Magenta outpaint failed after edit, fallback blur:", e)
            final_img = finalize_square_size(fallback_square_blur_fill(edited2))
            df.at[idx, SQUARE_COL] = "Yes (edit + fallback blur fill)"

    out_path = OUTPUT_DIR / f"row_{TARGET_EXCEL_ROW}_FINAL_square.png"
    final_img.save(out_path)

    df.at[idx, LOCAL_PATH_COL] = str(out_path.resolve())
    df.to_excel(OUTPUT_FILE, index=False)

    print("Saved final:", out_path.resolve())
    print("Saved output Excel:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
