import io, os, asyncio, json, re
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
from google import genai
from google.genai import types

MODEL_ID = os.getenv('MODEL_ID', 'neghani/plantvillage-resnet18')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
GEMINI_MODEL = os.getenv('GEMINI_MODEL', 'gemini-2.5-flash')
app = FastAPI(title='AI Plant Doctor API', version='1.0.0')
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_credentials=False, allow_methods=['*'], allow_headers=['*'])
processor = None
model = None
load_error = None

@app.on_event('startup')
def load_model():
    global processor, model, load_error
    try:
        processor = AutoImageProcessor.from_pretrained(MODEL_ID)
        model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
        model.to(DEVICE)
        model.eval()
    except Exception as exc:
        load_error = str(exc)

@app.get('/')
def root():
    return {'service': 'AI Plant Doctor API', 'model': MODEL_ID, 'ready': model is not None, 'error': load_error}

@app.get('/health')
def health():
    return {'ready': model is not None, 'model': MODEL_ID, 'device': DEVICE, 'error': load_error}

def analyze_with_gemini(image_bytes: bytes, mime_type: str):
    """Gemini provides a cautious visual second opinion, not a definitive diagnosis."""
    if not GEMINI_API_KEY:
        return {"enabled": False, "analysis": None, "assessment": "unavailable",
                "message": "Gemini chưa được cấu hình trên máy chủ."}
    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        prompt = (
            "Phân tích độc lập ảnh lá cây bằng tiếng Việt. Hãy nêu tên cây và bệnh có khả năng nhất nếu đủ cơ sở. "
            "Trả lời ngắn gọn theo đúng JSON object với các khóa: "
            "suspected_condition (chuỗi tên bệnh/cây nghi ngờ hoặc unknown), "
            "observed_signs (chuỗi mô tả dấu hiệu thực sự nhìn thấy), "
            "reasoning (chuỗi giải thích mức độ phù hợp với nhãn ResNet), "
            "alternatives (mảng tối đa 3 nguyên nhân khác có thể giống dấu hiệu), "
            "recommendation (chuỗi gợi ý kiểm tra/chăm sóc phổ thông), "
            "summary (một câu nhận xét chung). "
            "Nếu ảnh không rõ, không thấy lá, hoặc không đủ cơ sở thì assessment phải là uncertain. "
            "Không khẳng định chắc chắn bệnh chỉ từ một ảnh; không bịa dấu hiệu."
        )
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[prompt, types.Part.from_bytes(data=image_bytes, mime_type=mime_type)],
            config={"response_mime_type": "application/json"},
        )
        raw_text = response.text or "{}"
        try:
            parsed = json.loads(raw_text)
            if not isinstance(parsed, dict):
                raise ValueError("Gemini response is not an object")
        except (json.JSONDecodeError, ValueError):
            parsed = {"assessment": "uncertain", "summary": raw_text[:1500]}
        parsed["enabled"] = True
        parsed["model"] = GEMINI_MODEL
        parsed["analysis"] = parsed.get("summary") or parsed.get("reasoning") or raw_text[:1500]
        return parsed
    except Exception as exc:
        return {"enabled": True, "model": GEMINI_MODEL, "analysis": None,
                "assessment": "unavailable", "message": "Gemini chưa thể phân tích ảnh lúc này.",
                "detail": str(exc)[:300]}

def run_resnet(image: Image.Image):
    inputs = processor(images=image, return_tensors='pt')
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    with torch.inference_mode():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]
    values, indices = torch.topk(probs, k=min(3, len(probs)))
    top = []
    for score, idx in zip(values.tolist(), indices.tolist()):
        label = model.config.id2label.get(idx, str(idx))
        top.append({'label': label, 'confidence': round(score * 100, 1)})
    return top

def build_consensus(top, gemini_result):
    confidence = top[0]["confidence"]
    assessment = gemini_result.get("assessment", "unavailable")
    if assessment in ("unavailable", "uncertain", "disagree") or confidence < 50:
        status = "needs_review"
        title = "Chưa đủ cơ sở để kết luận chắc chắn"
        message = "Hai mô hình chưa đồng thuận hoặc độ tin cậy của ResNet18 còn thấp. Hãy chụp ảnh rõ hơn và kiểm tra thêm."
    elif confidence >= 70 and assessment == "agree":
        status = "likely_match"
        title = "Hai mô hình có kết quả tương đồng"
        message = "Kết quả có mức độ phù hợp tốt hơn, nhưng vẫn cần kiểm tra thực tế trước khi xử lý cây."
    else:
        status = "partial_match"
        title = "Kết quả cần được kiểm tra thêm"
        message = "Chưa đủ căn cứ để xem dự đoán là chính xác. Hãy đối chiếu dấu hiệu trên cây thực tế."
    return {"status": status, "title": title, "message": message}

@app.post('/predict')
async def predict(file: UploadFile = File(...)):
    if model is None or processor is None:
        raise HTTPException(status_code=503, detail='Mô hình AI chưa tải xong hoặc không tải được. Kiểm tra trạng thái /health.')
    if file.content_type not in ('image/jpeg', 'image/png', 'image/webp', 'image/bmp'):
        raise HTTPException(status_code=415, detail='Chỉ hỗ trợ ảnh JPG, PNG, WEBP hoặc BMP.')
    raw = await file.read()
    if len(raw) > 8 * 1024 * 1024:
        raise HTTPException(status_code=413, detail='Ảnh quá lớn. Vui lòng chọn ảnh dưới 8 MB.')
    try:
        image = Image.open(io.BytesIO(raw)).convert('RGB')
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail='Không đọc được ảnh. Hãy thử một ảnh khác.')

    # Run ResNet and Gemini independently in parallel for lower latency.
    resnet_task = asyncio.to_thread(run_resnet, image)
    gemini_task = asyncio.to_thread(analyze_with_gemini, raw, file.content_type)
    top, gemini_result = await asyncio.gather(resnet_task, gemini_task)
    confidence = top[0]['confidence']
    # Conservative agreement check: compare normalized text only; do not claim certainty.
    resnet_label = re.sub(r"[^a-z0-9]+", " ", top[0]["label"].lower()).strip()
    gemini_label = re.sub(r"[^a-z0-9]+", " ", str(gemini_result.get("suspected_condition", "")).lower()).strip()
    if gemini_label and gemini_label != "unknown" and (gemini_label in resnet_label or resnet_label in gemini_label):
        gemini_result["assessment"] = "agree"
    elif gemini_result.get("enabled") and gemini_result.get("suspected_condition"):
        gemini_result["assessment"] = "disagree"
    else:
        gemini_result["assessment"] = "uncertain"
    consensus = build_consensus(top, gemini_result)
    return {
        'model': MODEL_ID,
        'prediction': top[0]['label'],
        'confidence': confidence,
        'uncertain': confidence < 50,
        'top3': top,
        'gemini': gemini_result,
        'consensus': consensus,
        'note': 'Kết quả là tham khảo. Hai mô hình có thể cùng sai; cần đối chiếu với quan sát thực tế hoặc chuyên gia.'
    }
