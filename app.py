# app.py — Flask + Gemini OCR + Geometry-based portrait crop (no pretrained), Python 3.9 compatible

import os
import re
import json
import secrets
from typing import Optional
from dotenv import load_dotenv
from flask import Flask, render_template, request, send_from_directory, jsonify
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import cv2
import google.generativeai as genai

# ========= Config =========
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
MODEL_NAME = "gemini-2.0-flash"

UPLOAD_DIR = "uploads"
OUTPUT_DIR = "outputs"
FONT_DIR = "fonts"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FONT_DIR, exist_ok=True)

# Text coordinates (px) on the contract
COORDS = {
    "name": (159, 410),
    "nationality": (192, 433),
    "dob": (176, 460),
    "address": (254, 520),
    "id": (243, 575),
}

# Portrait paste box on the contract
BOX_X, BOX_Y = 619, 205                # top-left
BOX_W, BOX_H = int(round(760)), int(round(618))  # width, height

# Normalize CCCD card to a fixed canvas to crop portrait by layout ratio
NORMALIZED_W, NORMALIZED_H = 1012, 638
PORTRAIT_FRAC = (0.68, 0.10, 0.95, 0.92)   # left, top, right, bottom in normalized space
FALLBACK_FRAC = (0.65, 0.10, 0.98, 0.95)   # fallback if corners not found

app = Flask(__name__)

# ========= Font =========
def pick_font(font_path: Optional[str], size: int = 10) -> ImageFont.FreeTypeFont:
    candidates = []
    if font_path and os.path.exists(font_path):
        candidates.append(font_path)
    candidates += [
        os.path.join(FONT_DIR, "TimesNewRoman.ttf"),
        "C:/Windows/Fonts/times.ttf",
        "C:/Windows/Fonts/timesi.ttf",
        "C:/Windows/Fonts/timesbd.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/times.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in candidates:
        try:
            return ImageFont.truetype(p, size=size)
        except Exception:
            continue
    return ImageFont.load_default()

# ========= Gemini OCR =========
def gemini_ocr(pil_image: Image.Image) -> dict:
    if not GEMINI_API_KEY:
        raise RuntimeError("Thiếu GEMINI_API_KEY trong .env")
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel(MODEL_NAME)
    prompt = (
        "Bạn là trợ lý OCR cho CCCD Việt Nam. "
        "Chỉ trả JSON với khóa: name, nationality, dob, address, id. "
        "dob dạng dd/mm/yyyy nếu có. Không thêm giải thích."
    )
    resp = model.generate_content([prompt, pil_image])
    text = resp.text or ""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        raise RuntimeError("Gemini không trả JSON hợp lệ")
    data = json.loads(m.group())
    return {
        "name": data.get("name", "").strip(),
        "nationality": data.get("nationality", "").strip(),
        "dob": data.get("dob", "").strip(),
        "address": data.get("address", "").strip(),
        "id": data.get("id", "").strip(),
    }

# ========= Portrait extraction by geometry (no pretrained) =========
def _order_pts(pts: np.ndarray) -> np.ndarray:
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, bl, br], dtype="float32")

def _find_card_corners(bgr: np.ndarray) -> Optional[np.ndarray]:
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    edges = cv2.Canny(gray, 60, 180)
    edges = cv2.dilate(edges, np.ones((3,3), np.uint8), 1)
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
    img_area = h * w
    for c in cnts[:8]:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4 and cv2.contourArea(approx) > 0.2 * img_area:
            return approx.reshape(4, 2).astype("float32")
    return None

def _warp_to_normalized(bgr: np.ndarray, corners: np.ndarray) -> np.ndarray:
    src = _order_pts(corners)
    dst = np.array(
        [[0, 0], [NORMALIZED_W - 1, 0], [0, NORMALIZED_H - 1], [NORMALIZED_W - 1, NORMALIZED_H - 1]],
        dtype="float32"
    )
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(bgr, M, (NORMALIZED_W, NORMALIZED_H))

def extract_portrait(pil_image: Image.Image) -> Optional[Image.Image]:
    bgr = cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)
    corners = _find_card_corners(bgr)
    if corners is not None:
        norm = _warp_to_normalized(bgr, corners)
        h, w = norm.shape[:2]
        lx, ty, rx, by = PORTRAIT_FRAC
        x0, y0 = int(lx * w), int(ty * h)
        x1, y1 = int(rx * w), int(by * h)
        crop = norm[y0:y1, x0:x1]
        if crop.size > 0:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            return Image.fromarray(rgb)
    # Fallback: crop region in the original image at top-right
    h0, w0 = bgr.shape[:2]
    lx, ty, rx, by = FALLBACK_FRAC
    x0, y0 = int(lx * w0), int(ty * h0)
    x1, y1 = int(rx * w0), int(by * h0)
    crop = bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)

# ========= Rendering =========
def paste_face(canvas: Image.Image, face: Optional[Image.Image]) -> Image.Image:
    if face is None:
        return canvas
    target = Image.new("RGB", (BOX_W, BOX_H), "white")
    fw, fh = face.size
    s = min(BOX_W / float(fw), BOX_H / float(fh))
    ns = (max(1, int(fw * s)), max(1, int(fh * s)))
    fr = face.resize(ns, Image.LANCZOS)
    ox, oy = (BOX_W - ns[0]) // 2, (BOX_H - ns[1]) // 2
    target.paste(fr, (ox, oy))
    canvas.paste(target, (BOX_X, BOX_Y))
    return canvas

def draw_texts(canvas: Image.Image, info: dict, font_path: Optional[str]) -> Image.Image:
    font = pick_font(font_path, size=10)
    draw = ImageDraw.Draw(canvas)
    draw.text(COORDS["name"], info.get("name", ""), font=font, fill=(0, 0, 0))
    draw.text(COORDS["nationality"], info.get("nationality", ""), font=font, fill=(0, 0, 0))
    draw.text(COORDS["dob"], info.get("dob", ""), font=font, fill=(0, 0, 0))
    draw.text(COORDS["address"], info.get("address", ""), font=font, fill=(0, 0, 0))
    draw.text(COORDS["id"], info.get("id", ""), font=font, fill=(0, 0, 0))
    return canvas

# ========= Routes =========
@app.get("/")
def index():
    return render_template("index.html")

@app.post("/process")
def process():
    cccd = request.files.get("cccd")
    contract = request.files.get("contract")
    font_file = request.files.get("font")

    if not cccd or not contract:
        return jsonify({"ok": False, "error": "Thiếu file CCCD hoặc Hợp đồng"}), 400

    uid = secrets.token_hex(8)
    cccd_path = os.path.join(UPLOAD_DIR, f"{uid}_cccd.jpg")
    contract_path = os.path.join(UPLOAD_DIR, f"{uid}_contract.jpg")
    cccd.save(cccd_path)
    contract.save(contract_path)

    font_path: Optional[str] = None
    if font_file and font_file.filename:
        font_path = os.path.join(UPLOAD_DIR, f"{uid}_font.ttf")
        font_file.save(font_path)

    cccd_img = Image.open(cccd_path).convert("RGB")
    contract_img = Image.open(contract_path).convert("RGB")

    info = gemini_ocr(cccd_img)
    face = extract_portrait(cccd_img)   # no pretrained

    result = contract_img.copy()
    result = draw_texts(result, info, font_path)
    result = paste_face(result, face)

    out_name = f"hopdong_{uid}.jpg"
    out_path = os.path.join(OUTPUT_DIR, out_name)
    result.save(out_path, "JPEG", quality=95)

    return jsonify({"ok": True, "download": f"/download/{out_name}", "info": info})

@app.get("/download/<fname>")
def download(fname):
    return send_from_directory(OUTPUT_DIR, fname, as_attachment=True)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=True)
