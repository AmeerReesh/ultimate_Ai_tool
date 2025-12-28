import os
import re
import json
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
OUTPUT_FILE = r"C:\Users\Ameer\Desktop\My Projects\12       Spiky\hamburger bros\claid-batch\hamburgerPros GEMINI AUTO ROW33 - LOCAL ONLY.xlsx"

TARGET_EXCEL_ROW = 33  # ✅

IMAGE_COL = "Image Src"
TITLE_COL_CANDIDATES = ["Title", "Product Title", "Name"]

# output columns (added if missing)
DECISION_COL = "Gemini Action"
REASON_COL = "Gemini Reason"
CONF_COL = "Gemini Confidence"
SCENE_COL = "Gemini Scene Suggestion"
LOCAL_PATH_COL = "Gemini Output Local Path"

# models
TEXT_MODEL = "gemini-2.5-flash"          # analysis/decision
IMAGE_MODEL = "gemini-2.5-flash-image"   # Nano Banana image edit

OUTPUT_IMAGES_DIR = Path("gemini_outputs")

CONFIDENCE_THRESHOLD = 0.70   # only edit if confident
MAX_RETRIES = 5               # for transient quota/rate issues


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
- If the background already looks premium and correct for e-commerce (clean lifestyle scene or clean studio) AND the product is clearly visible, choose KEEP.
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

GOAL:
- Keep the product EXACTLY the same (shape, proportions, colors, materials, branding, logos, text).
- Do NOT add/remove any parts of the product.
- Do NOT add any text, watermark, logo, people, hands.

TASK:
1) Extract the product cleanly (perfect edges, no leftover background artifacts).
2) Place it into this premium background scene:
{scene_suggestion}

STYLE:
- Photorealistic, premium e-commerce catalog quality.
- Natural lighting consistent with the scene.
- Add a subtle realistic shadow so it sits naturally.
- Background should be supportive and minimal (no clutter).

Product title (context): {product_title}
Extra notes: {notes_for_edit}
"""


# =========================
# HELPERS
# =========================
def download_image(url: str) -> Image.Image:
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    img = Image.open(BytesIO(r.content))
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")
    return img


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
    # attempt to locate first JSON object in response
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        raise RuntimeError(f"Could not find JSON in model response: {text[:300]}")
    return json.loads(m.group(0))


def parse_retry_delay_seconds(err_text: str) -> int | None:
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
        scene_suggestion=scene_suggestion or "a premium modern interior relevant to the product",
        notes_for_edit=notes_for_edit or "",
    )

    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = client.models.generate_content(
                model=IMAGE_MODEL,
                contents=[prompt, image],
            )
            parts = getattr(resp, "parts", None) or []
            for p in parts:
                if getattr(p, "inline_data", None) is not None:
                    return p.as_image()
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


def main():
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise SystemExit("Missing GEMINI_API_KEY in .env")

    OUTPUT_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_excel(INPUT_FILE)

    # Ensure columns exist
    for col in [DECISION_COL, REASON_COL, CONF_COL, SCENE_COL, LOCAL_PATH_COL]:
        if col not in df.columns:
            df[col] = ""

    # Find title column
    title_col = next((c for c in TITLE_COL_CANDIDATES if c in df.columns), None)

    idx = TARGET_EXCEL_ROW - 2
    if idx < 0 or idx >= len(df):
        raise RuntimeError(f"Row {TARGET_EXCEL_ROW} out of range for this sheet.")

    image_url = str(df.iloc[idx][IMAGE_COL]).strip()
    product_title = str(df.iloc[idx][title_col]).strip() if title_col else ""

    print("Row:", TARGET_EXCEL_ROW)
    print("Title:", product_title)
    print("Image URL:", image_url)

    if not image_url or image_url.lower() in ("nan", "none"):
        raise RuntimeError(f"No valid URL in row {TARGET_EXCEL_ROW} / column '{IMAGE_COL}'")

    client = genai.Client(api_key=api_key)

    print("Downloading source image...")
    src_img = download_image(image_url)

    print("Analyzing background...")
    try:
        decision = gemini_analyze_decision(client, src_img, product_title)
    except Exception as e:
        # Fallback (safe): if analysis fails, default to editing with a generic scene
        print("Analyze failed, fallback to EDIT_REPLACE_BG. Error:", str(e)[:200])
        decision = {
            "action": "EDIT_REPLACE_BG",
            "confidence": 0.8,
            "reason": "Analysis failed; defaulting to safe enhancement.",
            "scene_suggestion": "a premium modern interior relevant to the product type",
            "notes_for_edit": "Ensure perfect product cutout and no changes to the product."
        }

    action = (decision.get("action") or "KEEP").upper()
    confidence = float(decision.get("confidence") or 0.0)
    reason = decision.get("reason") or ""
    scene_suggestion = decision.get("scene_suggestion") or ""
    notes_for_edit = decision.get("notes_for_edit") or ""

    df.at[idx, DECISION_COL] = action
    df.at[idx, CONF_COL] = confidence
    df.at[idx, REASON_COL] = reason
    df.at[idx, SCENE_COL] = scene_suggestion

    print(f"Decision: {action} (confidence={confidence})")
    print("Reason:", reason)

    # Conservative gating
    if action == "KEEP" or confidence < CONFIDENCE_THRESHOLD:
        print("KEEP: No edit performed.")
        df.at[idx, LOCAL_PATH_COL] = ""
        df.to_excel(OUTPUT_FILE, index=False)
        print("Saved output Excel:", OUTPUT_FILE)
        return

    print("Editing with Gemini (local only)...")
    out_img = gemini_edit_image(client, src_img, product_title, scene_suggestion, notes_for_edit)

    out_path = OUTPUT_IMAGES_DIR / f"row_{TARGET_EXCEL_ROW}_gemini.png"
    out_img.save(out_path)

    df.at[idx, LOCAL_PATH_COL] = str(out_path.resolve())
    df.to_excel(OUTPUT_FILE, index=False)

    print("Saved local image:", out_path.resolve())
    print("Saved output Excel:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
