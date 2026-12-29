import io
import os
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

MODEL_ID = os.getenv("MODEL_ID", "neghani/plantvillage-resnet18")
MODEL_REVISION = os.getenv("MODEL_REVISION", "v1.1")
MAX_UPLOAD_BYTES = 8 * 1024 * 1024

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
app = FastAPI(title="AI Plant Doctor ResNet API", version="2.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

processor = None
model = None
load_error = None

@app.on_event("startup")
def load_model():
    global processor, model, load_error
    try:
        processor = AutoImageProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
        model = AutoModelForImageClassification.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
        model.to(DEVICE)
        model.eval()
        load_error = None
    except Exception as exc:
        processor = None
        model = None
        load_error = f"{type(exc).__name__}: {str(exc)[:400]}"
        print(f"Model load failed: {load_error}")

@app.get("/")
def root():
    return {
        "service": "AI Plant Doctor ResNet API",
        "ready": model is not None,
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "gemini": "Gemini is handled by Netlify Functions",
        "error": load_error,
    }

@app.get("/health")
def health():
    return {
        "ready": model is not None,
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "device": DEVICE,
        "error": load_error,
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None or processor is None:
        raise HTTPException(status_code=503, detail="ResNet18 chưa sẵn sàng. Kiểm tra /health và Render Logs.")
    allowed = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
    if file.content_type not in allowed:
        raise HTTPException(status_code=415, detail="Chỉ hỗ trợ ảnh JPG, PNG, WEBP hoặc BMP.")
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Tệp ảnh đang trống.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Ảnh quá lớn. Hãy chọn ảnh dưới 8 MB.")
    try:
        with Image.open(io.BytesIO(raw)) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Không đọc được ảnh.")
    if image.width < 160 or image.height < 160:
        raise HTTPException(status_code=400, detail="Ảnh quá nhỏ. Hãy chọn ảnh ít nhất 160 × 160 pixel.")

    inputs = processor(images=image, return_tensors="pt")
    inputs = {key: value.to(DEVICE) for key, value in inputs.items()}
    with torch.inference_mode():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]
    values, indices = torch.topk(probs, k=min(3, len(probs)))
    top3 = []
    for score, index in zip(values.tolist(), indices.tolist()):
        label = model.config.id2label.get(index, str(index))
        top3.append({
            "label": label,
            "confidence": round(float(score) * 100, 1),
            "score": round(float(score), 4),
        })
    margin = top3[0]["score"] - (top3[1]["score"] if len(top3) > 1 else 0.0)
    return {
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "prediction": top3[0]["label"],
        "confidence": top3[0]["confidence"],
        "margin": round(margin, 4),
        "uncertain": top3[0]["confidence"] < 50 or margin < 0.08,
        "top3": top3,
        "note": "Điểm Softmax chỉ là điểm số tương đối của mô hình, không phải xác suất chẩn đoán đúng. Ảnh ngoài phạm vi dữ liệu có thể bị phân loại sai.",
    }
