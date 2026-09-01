# Web App - Inference Guide

Tôi đã tạo hai web app để inference với model:

## 📋 Lựa Chọn

### 1️⃣ **Streamlit App** (Khuyến Nghị - Đơn Giản Nhất)
✅ Nhanh nhất để setup  
✅ Không cần frontend code  
✅ Beautiful UI tự động  
✅ Dễ tùy chỉnh  

### 2️⃣ **Flask App** (REST API + HTML Frontend)
✅ REST API có thể dùng lại  
✅ Custom HTML/CSS/JS  
✅ Có thể deploy như web service  
✅ Linh hoạt hơn  

---

## 🚀 Chạy Streamlit App

### Setup (Chỉ cần lần đầu)

```bash
# Install streamlit nếu chưa có
pip install streamlit

# Hoặc thêm vào requirements.txt
echo "streamlit>=1.28.0" >> requirements.txt
pip install -r requirements.txt
```

### Chạy App

```bash
streamlit run app_streamlit.py
```

**Output:**
```
You can now view your Streamlit app in your browser.

Local URL: http://localhost:8501
Network URL: http://192.168.x.x:8501
```

### Tính Năng

✨ **Input Text Box** - Nhập text tiếng Việt  
✨ **Example Buttons** - Click để load ví dụ  
✨ **Real-time Prediction** - Kết quả hiển thị ngay  
✨ **Confidence Score** - Dạng progress bar  
✨ **Preprocessing Details** - Xem text được xử lý như thế nào  
✨ **Probabilities Chart** - Biểu đồ cho tất cả classes  
✨ **Settings Sidebar** - Tuỳ chỉnh UI  

---

## 🌐 Chạy Flask App

### Setup

```bash
# Install Flask nếu chưa có
pip install flask

# Hoặc thêm vào requirements.txt
echo "flask>=2.3.0" >> requirements.txt
pip install -r requirements.txt
```

### Chạy App

```bash
python app_flask.py
```

**Output:**
```
[INFO] Loading model...
[INFO] Model loaded successfully!

================================================================================
FLASK APP STARTING
================================================================================
Device: cuda
Model: PhoBERT-base
URL: http://localhost:5000
================================================================================

 * Running on http://0.0.0.0:5000
 * Press CTRL+C to quit
```

Sau đó mở browser:
```
http://localhost:5000
```

### Tính Năng

✨ **HTML Interface** - Giao diện đẹp, responsive  
✨ **Real-time Prediction** - AJAX request, không reload  
✨ **REST API** - Có thể gọi từ Python/JavaScript  
✨ **Input Validation** - Kiểm tra input tự động  
✨ **Dark Mode Friendly** - Hoạt động tốt cả trong dark mode  

### REST API Endpoints

#### Predict

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Em được làm fan cứng luôn rồi"}'
```

**Response:**
```json
{
  "success": true,
  "result": {
    "label": "CLEAN",
    "emoji": "🟢",
    "confidence": 0.9523,
    "label_id": 0,
    "probabilities": {
      "CLEAN": 0.9523,
      "OFFENSIVE": 0.0364,
      "HATE": 0.0113
    },
    "preprocessed_text": "em được làm fan cứng luôn rồi"
  }
}
```

#### Get Model Info

```bash
curl http://localhost:5000/api/info
```

**Response:**
```json
{
  "model": "PhoBERT-base",
  "device": "cuda",
  "labels": {
    "0": "CLEAN",
    "1": "OFFENSIVE",
    "2": "HATE"
  },
  "classes": [
    {
      "id": 0,
      "name": "CLEAN",
      "emoji": "🟢",
      "description": "Non-offensive content"
    },
    ...
  ]
}
```

#### Health Check

```bash
curl http://localhost:5000/health
```

---

## 📂 File Structure

```
project/
├── app_streamlit.py          ← Streamlit app
├── app_flask.py              ← Flask app
├── templates/
│   └── index.html            ← HTML template
├── static/
│   ├── style.css             ← Styling
│   └── script.js             ← Frontend logic
├── weight/
│   └── best.pth              ← Model weights
└── src/
    ├── models/               ← Model classes
    ├── preprocess/           ← Preprocessing functions
    └── dataset/              ← Data loaders
```

---

## 🔧 Troubleshooting

### Streamlit: "ModuleNotFoundError"

```bash
# Chắc chắn các dependencies đã cài
pip install -r requirements.txt
pip install streamlit torch transformers scikit-learn pandas numpy

# Chạy lại
streamlit run app_streamlit.py
```

### Flask: "No such file or directory: weight/best.pth"

```bash
# Kiểm tra đường dẫn model
ls weight/

# Model phải trong folder weight/
# Nếu ở chỗ khác, sửa path trong app_flask.py
```

### Port 5000 đã bận

```bash
# Sử dụng port khác
python app_flask.py --port 8080

# Hoặc sửa trong app_flask.py
app.run(port=8080)
```

### CUDA Memory Error

```bash
# Sử dụng CPU
# Trong app, sửa dòng:
DEVICE = torch.device("cpu")
```

---

## 💡 Sử Dụng API từ Python

### Streamlit

```python
# Không hỗ trợ API call trực tiếp
# Chỉ dùng UI
```

### Flask

```python
import requests

# Predict
response = requests.post(
    'http://localhost:5000/api/predict',
    json={'text': 'Đấy là cách hay'}
)

result = response.json()
print(result['result']['label'])
print(result['result']['confidence'])

# Get info
info = requests.get('http://localhost:5000/api/info')
print(info.json())
```

---

## 🚀 Deploy

### Deploy Streamlit (Miễn Phí)

```bash
# Push code lên GitHub
git add .
git commit -m "Add Streamlit app"
git push

# Deploy trên Streamlit Cloud
# https://share.streamlit.io/
# Chọn repo → app_streamlit.py → Deploy
```

### Deploy Flask (DigitalOcean, Heroku, etc.)

```bash
# Tạo Procfile
echo "web: gunicorn app_flask:app" > Procfile

# Tạo requirements.txt
pip freeze > requirements.txt

# Push to Heroku
heroku login
heroku create your-app-name
git push heroku main
```

---

## 📊 Benchmarks

| Aspect | Streamlit | Flask |
|--------|-----------|-------|
| Setup Time | 2 min | 5 min |
| Load Time | ~3 sec | ~2 sec |
| UI Customization | Limited | Full control |
| REST API | ❌ | ✅ |
| Deploy Ease | ✅ Easy | Medium |
| Performance | Good | Better |

---

## 🎯 Khuyến Nghị

**Dùng Streamlit nếu:**
- ✅ Muốn setup nhanh
- ✅ Không cần API
- ✅ UI đơn giản là được

**Dùng Flask nếu:**
- ✅ Cần REST API
- ✅ Muốn custom UI
- ✅ Deploy như production service

---

## 📝 Chạy Cả Hai Cùng Lúc

```bash
# Terminal 1: Streamlit
streamlit run app_streamlit.py

# Terminal 2: Flask
python app_flask.py

# Streamlit: http://localhost:8501
# Flask: http://localhost:5000
```

---

## 🔐 Security Notes

⚠️ **PRODUCTION:**
- Thêm input validation
- Rate limiting
- Authentication
- CORS setup

```python
# Ví dụ: Add CORS to Flask
from flask_cors import CORS
CORS(app)
```

---

## 📞 Support

Nếu có lỗi:
1. Check logs: `stderr` in terminal
2. Check model path: `weight/best.pth`
3. Check dependencies: `pip list`
4. Check GPU: `nvidia-smi`

---

**Chọn Streamlit để nhanh, chọn Flask để flexible! 🚀**
