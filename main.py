import io, os, asyncio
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
GEMINI_MODEL = os.getenv('GEMINI_MODEL', 'gemini-3.8-flash')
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

def analyze_with_gemini(image_bytes: bytes, mime_type: str, resnet_prediction: str):
    """Optional second opinion. Never blocks the ResNet result if Gemini is unavailable."""
    if not GEMINI_API_KEY:
        return {"enabled": False, "analysis": None, "message": "Gemini chưa được cấu hình trên máy chủ."}
    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        prompt = (
            "Bạn là trợ lý quan sát sức khỏe cây trồng. Hãy phân tích thận trọng ảnh lá cây này bằng tiếng Việt. "
            "Mô hình phân loại ResNet18 đang dự đoán: '" + resnet_prediction + "'. "
            "Đây chỉ là thông tin tham khảo, không được mặc định dự đoán đó là đúng. "
            "Nêu: (1) dấu hiệu thực sự nhìn thấy trong ảnh, (2) khả năng phù hợp hoặc không phù hợp với dự đoán ResNet, "
            "(3) các nguyên nhân khác có thể giống dấu hiệu này, (4) cách kiểm tra/ chăm sóc an toàn ở mức phổ thông. "
            "Nếu ảnh không rõ, không thấy lá, hoặc không đủ cơ sở xác định bệnh thì phải nói rõ không thể kết luận. "
            "Không khẳng định chắc chắn chỉ từ một ảnh và không tự bịa chi tiết không nhìn thấy."
        )
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=[prompt, types.Part.from_bytes(data=image_bytes, mime_type=mime_type)],
        )
        return {"enabled": True, "model": GEMINI_MODEL, "analysis": response.text or "Gemini không trả về nội dung."}
    except Exception as exc:
        # Keep the primary classifier available even if the optional service fails.
        return {"enabled": True, "model": GEMINI_MODEL, "analysis": None,
                "error": "Không thể phân tích bằng Gemini lúc này.", "detail": str(exc)[:300]}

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
    confidence = top[0]['confidence']
    # Gemini is an optional second opinion; ResNet remains the primary classifier.
    gemini_result = await asyncio.to_thread(
        analyze_with_gemini, raw, file.content_type, top[0]['label']
    )
    return {
        'model': MODEL_ID,
        'prediction': top[0]['label'],
        'confidence': confidence,
        'uncertain': confidence < 50,
        'top3': top,
        'gemini': gemini_result,
        'note': 'ResNet18 được huấn luyện trên bộ ảnh PlantVillage. Phân tích Gemini là ý kiến tham khảo bổ sung. Kết quả từ ảnh không thay thế kiểm tra thực tế; ảnh thực địa có thể cho kết quả kém chính xác hơn.'
    }
