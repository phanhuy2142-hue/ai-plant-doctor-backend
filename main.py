import io, os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

MODEL_ID = os.getenv('MODEL_ID', 'neghani/plantvillage-resnet18')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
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
    return {
        'model': MODEL_ID,
        'prediction': top[0]['label'],
        'confidence': confidence,
        'uncertain': confidence < 50,
        'top3': top,
        'note': 'Mô hình được huấn luyện trên bộ ảnh PlantVillage. Kết quả chỉ mang tính tham khảo; ảnh thực địa có thể cho kết quả kém chính xác hơn.'
    }
