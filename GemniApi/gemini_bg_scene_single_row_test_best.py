import os
import re
import json
import time
import base64
from io import BytesIO
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import requests
from PIL import Image
from dotenv import load_dotenv
from google import genai


# =========================
# CONFIG
# =========================
INPUT_FILE = r"C:\Users\Ameer\Desktop\My Projects\12       Spiky\hamburger bros\claid-batch\hamburgerPros product images -AI workflow with Claid Ai - Cleaned.xlsx"
OUTPUT_FILE = r"C:\Users\Ameer\Desktop\My Projects\12       Spiky\hamburger bros\claid-batch\hamburgerPros GEMINI AUTO ROW33 - LOCAL ONLY v2.xlsx"

TARGET_EXCEL_ROW = 33  # ✅

IMAGE_COL = "Image Src"
TITLE_COL_CANDIDATES = ["Title", "Product Title", "Name"]

# Output columns
DECISION_COL = "Gemini Action"
REASON_COL = "Gemini Reason"
CONF_COL = "Gemini Confidence"
SCENE_COL = "Gemini Scene Suggestion"
LOCAL_PATH_COL = "Gemini Output Local Path"
SKIP_COL = "Skipped? / Why"
SQUARE_COL = "Square Applied?"

# Models
TEXT_MODEL = "gemini-2.5-flash"          # analysis/decision
IMAGE_MODEL = "gemini-2.5-flash-image"   # image edit (Nano Banana)

OUTPUT_IMAGES_DIR = Path("gemini_outputs")

# Behavior knobs
CONFIDENCE_THRESHOLD = 0.70
MAX_RETRIES = 5
TIMEOUT_SECS = 60

# Cheap skip heuristic (save points)
ENABLE_CHEAP_SKIP = True
CHEAP_SKIP_REQUIRES_SQUARE = True
CHEAP_SKIP_WHITE_BORDER_THRESHOLD = 0.75
CHEAP_SKIP_SAMPLE_BORDER_PX = 20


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
- If the background already looks premium and correct for e-commerce (clean lifestyle scene or clean studio)
  AND the product is clearly visible and not visually damaged by background artifacts, choose KEEP.
- If the background is pure white (studio), choose EDIT_REPLACE_BG (we want a premium relevant lifestyle background).
- If the background is messy/ugly/cluttered/distracting/low-quality OR makes the product hard to see, choose EDIT_REPLACE_BG.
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
"""

EDIT_PROMPT_TEMPLATE = """
Edit the provided product photo.

ABSOLUTE REQUIREMENTS:
- Output must be a SQUARE 1:1 image composition.
- Do NOT crop the product; keep the full product visible with comfortable margins.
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
- Add a subtle realistic shadow so it sits naturally.

Product title (context): {product_title}
Extra notes: {notes_for_edit}
"""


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
    if not url or url.lower() in ("nan", "none"):
        return False, "Empty URL"
    if not is_http_url(url):
        return False, "Not an http(s) URL"

    ct = head_content_type(url)
    if ct and ct.startswith("image/"):
        return True, f"HEAD Content-Type ok: {ct}"

    ct2 = get_content_type(url)
    if ct2 and ct2.startswith("image/"):
        return True, f"GET Content-Type ok: {ct2}"

    # Fallback: try open as image
    try:
        _ = download_image(url)
        return True, "PIL could open the content as image"
    except Exception:
        return False, f"Not an image (Content-Type: {ct or ct2 or 'unknown'})"


# =========================
# CHEAP SKIP HEURISTICS
# =========================
def _near_white_ratio(img: Image.Image, border_px: int = 20) -> float:
    rgb = img.convert("RGB") if img.mode != "RGB" else img
    w, h = rgb.size
    bp = max(1, min(border_px, min(w, h) // 4))

    regions = [
        rgb.crop((0, 0, w, bp)),         # top
        rgb.crop((0, h - bp, w, h)),     # bottom
        rgb.crop((0, 0, bp, h)),         # left
        rgb.crop((w - bp, 0, w, h)),     # right
    ]

    total = 0
    white = 0
    for reg in regions:
        pixels = list(reg.getdata())
        for (r, g, b) in pixels:
            total += 1
            if r > 240 and g > 240 and b > 240:
                white += 1
    return (white / total) if total else 0.0


def cheap_skip_keep(img: Image.Image) -> Tuple[bool, str]:
    if not ENABLE_CHEAP_SKIP:
        return False, "Cheap skip disabled"

    w, h = img.size
    if CHEAP_SKIP_REQUIRES_SQUARE and w != h:
        return False, "Not square => cannot cheap-skip"

    white_border = _near_white_ratio(img, CHEAP_SKIP_SAMPLE_BORDER_PX)
    if white_border >= CHEAP_SKIP_WHITE_BORDER_THRESHOLD:
        return False, f"Border looks white ({white_border:.2f}) => likely studio => should edit"

    return True, f"Square and border not white ({white_border:.2f}) => likely already OK"


# =========================
# GEMINI: robust image conversion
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
    """
    Converts various google.genai image representations into PIL.Image.Image.
    Fixes your current crash (pydantic Image != PIL Image).
    """
    if isinstance(obj, Image.Image):
        return obj

    # inline_data-like object
    if hasattr(obj, "data"):
        data = getattr(obj, "data", None)
        if isinstance(data, (bytes, bytearray)):
            b = bytes(data)
            im = Image.open(BytesIO(b))
            return im.convert("RGB") if im.mode not in ("RGB", "RGBA") else im
        if isinstance(data, memoryview):
            b = data.tobytes()
            im = Image.open(BytesIO(b))
            return im.convert("RGB") if im.mode not in ("RGB", "RGBA") else im
        if isinstance(data, str):
            b = _maybe_base64_to_bytes(data)
            if b:
                im = Image.open(BytesIO(b))
                return im.convert("RGB") if im.mode not in ("RGB", "RGBA") else im

    # Sometimes response parts may have inline_data nested
    if hasattr(obj, "inline_data"):
        return to_pil_image(getattr(obj, "inline_data"))

    # Last resort: try bytes(obj)
    try:
        b = bytes(obj)
        im = Image.open(BytesIO(b))
        return im.convert("RGB") if im.mode not in ("RGB", "RGBA") else im
    except Exception:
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
    if m:
        return int(m.group(1))
    m = re.search(r"retryDelay\\?\"\\?s*:\\?\"(\d+)s\\?\"", err_text)
    if m:
        return int(m.group(1))
    return None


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
            is_quota = ("QuotaFailure" in err_text) or ("RESOURCE_EXHAUSTED" in err_text) or ("429" in err_text)
            if not is_quota or attempt == MAX_RETRIES:
                raise
            delay = parse_retry_delay_seconds(err_text) or (2 ** (attempt - 1))
            print(f"[Retry {attempt}/{MAX_RETRIES}] analyze quota/rate, waiting {delay}s...")
            time.sleep(delay)
    raise RuntimeError(f"Analyze failed: {last_err}")


def gemini_edit_image(client, image: Image.Image, product_title: str, scene_suggestion: str, notes_for_edit: str) -> Image.Image:
    prompt = EDIT_PROMPT_TEMPLATE.format(
        product_title=product_title or "",
        scene_suggestion=scene_suggestion or "a premium modern interior relevant to the product type",
        notes_for_edit=notes_for_edit or "",
    )

    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = client.models.generate_content(
                model=IMAGE_MODEL,
                contents=[prompt, image],
            )

            # Some versions return parts on resp, some on candidates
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

                # fallback if as_image exists
                if hasattr(p, "as_image"):
                    try:
                        im_obj = p.as_image()
                        return to_pil_image(im_obj)
                    except Exception:
                        pass

            raise RuntimeError("Gemini returned no image (no inline_data).")
        except Exception as e:
            last_err = e
            err_text = str(e)
            is_quota = ("QuotaFailure" in err_text) or ("RESOURCE_EXHAUSTED" in err_text) or ("429" in err_text)
            if not is_quota or attempt == MAX_RETRIES:
                raise
            delay = parse_retry_delay_seconds(err_text) or (2 ** (attempt - 1))
            print(f"[Retry {attempt}/{MAX_RETRIES}] edit quota/rate, waiting {delay}s...")
            time.sleep(delay)

    raise RuntimeError(f"Edit failed: {last_err}")


# =========================
# SQUARE ENFORCEMENT (no crop)
# =========================
def ensure_square_canvas(img: Image.Image, background=(255, 255, 255)) -> Tuple[Image.Image, bool]:
    img = to_pil_image(img)  # ✅ fix: guarantee PIL
    w, h = img.size
    if w == h:
        return img.convert("RGB"), False

    side = max(w, h)

    if img.mode == "RGBA":
        canvas = Image.new("RGBA", (side, side), (background[0], background[1], background[2], 255))
        x = (side - w) // 2
        y = (side - h) // 2
        canvas.paste(img, (x, y), img)
        return canvas.convert("RGB"), True

    canvas = Image.new("RGB", (side, side), background)
    x = (side - w) // 2
    y = (side - h) // 2
    canvas.paste(img.convert("RGB"), (x, y))
    return canvas, True


# =========================
# MAIN
# =========================
def main():
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("Missing GEMINI_API_KEY in .env")

    OUTPUT_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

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

    # 1) Skip if URL is not an image
    ok, why = is_image_url(image_url)
    if not ok:
        print("SKIP:", why)
        df.at[idx, SKIP_COL] = f"SKIP: {why}"
        df.at[idx, DECISION_COL] = "SKIP_NOT_IMAGE"
        df.to_excel(OUTPUT_FILE, index=False)
        print("Saved output Excel:", OUTPUT_FILE)
        return

    print("URL check:", why)

    print("Downloading source image...")
    src_img = download_image(image_url)

    # 2) Cheap skip to save points (only if very likely OK)
    do_skip, skip_reason = cheap_skip_keep(src_img)
    if do_skip:
        print("CHEAP KEEP:", skip_reason)
        df.at[idx, SKIP_COL] = f"CHEAP_KEEP: {skip_reason}"
        df.at[idx, DECISION_COL] = "KEEP"
        df.at[idx, CONF_COL] = 1.0
        df.at[idx, REASON_COL] = skip_reason
        df.at[idx, LOCAL_PATH_COL] = ""
        df.at[idx, SQUARE_COL] = "No (kept original)"
        df.to_excel(OUTPUT_FILE, index=False)
        print("Saved output Excel:", OUTPUT_FILE)
        return

    # 3) Gemini decision (only if needed)
    client = genai.Client(api_key=api_key)

    print("Analyzing background with Gemini...")
    decision = gemini_analyze_decision(client, src_img, product_title)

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

    print(f"Decision: {action} (confidence={confidence})")
    print("Reason:", reason)

    # 4) Keep if decided so
    if action == "KEEP" or confidence < CONFIDENCE_THRESHOLD:
        print("KEEP: No edit performed (saving points).")
        df.at[idx, LOCAL_PATH_COL] = ""
        df.at[idx, SQUARE_COL] = "No (kept original)"
        df.to_excel(OUTPUT_FILE, index=False)
        print("Saved output Excel:", OUTPUT_FILE)
        return

    # 5) Edit
    print("Editing with Gemini (local only)...")
    out_img = gemini_edit_image(client, src_img, product_title, scene_suggestion, notes_for_edit)

    # 6) Enforce square 1:1 (no crop)
    out_img_sq, changed = ensure_square_canvas(out_img, background=(255, 255, 255))
    df.at[idx, SQUARE_COL] = "Yes (padded to 1:1)" if changed else "Already 1:1"

    out_path = OUTPUT_IMAGES_DIR / f"row_{TARGET_EXCEL_ROW}_gemini_square.png"
    out_img_sq.save(out_path)

    df.at[idx, LOCAL_PATH_COL] = str(out_path.resolve())
    df.to_excel(OUTPUT_FILE, index=False)

    print("Saved local image:", out_path.resolve())
    print("Saved output Excel:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
