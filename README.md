# 📚 Local Notebook RAG for Developers

Hệ thống RAG tự động tăng cường Cline + GaussO với tài liệu kỹ thuật của team.

**✨ Không cần copy/paste** - Context được inject tự động!

---

## 🏗️ Cách Hoạt Động

```
┌─────────┐     ┌──────────────┐     ┌─────────┐
│  Cline  │────▶│  RAG Proxy   │────▶│ GaussO  │
│  Query  │     │ (tự động     │     │(Samsung)│
│         │     │  inject ctx) │     │         │
└─────────┘     └──────┬───────┘     └─────────┘
                       │
                ┌──────▼───────┐
                │  ChromaDB    │
                │ (tài liệu    │
                │  của team)   │
                └──────────────┘
```

---

## 🚀 Hướng Dẫn Sử Dụng

### Bước 0: Cài Đặt Dependencies

```bash
cd e:\Github.com\notebook-llm\local-notebook
pip install -r requirements.txt
```

### Bước 1: Cấu Hình GaussO Endpoint

Mở `config.py` và sửa dòng 50-52:

```python
GAUSSO_BASE_URL = "http://your-gausso-server:port/v1"  # ← URL thật
GAUSSO_API_KEY = "your-api-key"                        # ← API key
GAUSSO_MODEL = "gausso"                                # ← Tên model
```

Hoặc set environment variables (Windows):
```cmd
set GAUSSO_BASE_URL=http://your-gausso-server:8080/v1
set GAUSSO_API_KEY=your-key
```

### Bước 2: Upload Tài Liệu

**Mở Terminal 1:**
```bash
python app.py
```

**Sau đó:**
1. Mở browser → `http://127.0.0.1:7860`
2. Tab **"📄 Upload Documents"** → Kéo thả files (PDF, MD, DOCX, TXT)
3. Click **"🚀 Process Documents"**
4. Đợi embedding hoàn tất

> ⏱️ Lần đầu chạy sẽ mất vài phút để download model embedding (~420MB)

### Bước 3: Chạy RAG Proxy

**Mở Terminal 2** (giữ terminal này mở):
```bash
python run_proxy.py
```

**Output mong đợi:**
```
✅ RAG Service initialized with 57 chunks
📡 Forwarding to GaussO at: http://...
INFO:     Uvicorn running on http://127.0.0.1:8000
```

### Bước 4: Cấu Hình Cline

Trong VS Code, mở Cline settings:

| Setting | Giá trị |
|---------|---------|
| **API Provider** | `openai-compatible` |
| **Base URL** | `http://127.0.0.1:8000/v1` |
| **API Key** | `not-needed` |

### Bước 5: Sử Dụng!

Giờ khi hỏi Cline, proxy sẽ tự động:
1. Tìm tài liệu liên quan trong ChromaDB
2. Inject context vào prompt
3. Forward đến GaussO

---

## 📁 Cấu Trúc Project

```
local-notebook/
├── run_proxy.py       # ⭐ Chạy RAG Proxy (bước 3)
├── app.py             # UI upload documents (bước 2)
├── config.py          # Cấu hình (bước 1)
├── requirements.txt   # Dependencies
└── src/               # Core components
```

---

## ⚙️ Cấu Hình Nâng Cao

Trong `config.py`:

| Tham số | Mặc định | Mô tả |
|---------|----------|-------|
| `PROXY_PORT` | 8000 | Port của RAG Proxy |
| `CHUNK_SIZE` | 512 | Kích thước chunk |
| `TOP_K_RESULTS` | 5 | Số kết quả RAG trả về |
| `RAG_ENABLED` | True | Bật/tắt RAG |

---

## 🔍 Debug & Kiểm Tra

| URL | Mô tả |
|-----|-------|
| `http://127.0.0.1:8000/` | Health check |
| `http://127.0.0.1:8000/rag/stats` | Số chunks đã index |
| `http://127.0.0.1:7860/` | Gradio UI |

---

## ❓ FAQ

**Q: Lỗi `404 Not Found` cho `/v1`?**  
A: Bình thường - Cline gọi `/v1/chat/completions`, không phải `/v1`

**Q: Làm sao thêm tài liệu mới?**  
A: Chạy `python app.py` → Upload thêm files → Không cần restart proxy

**Q: Model embedding nào được dùng?**  
A: `paraphrase-multilingual-MiniLM-L12-v2` (hỗ trợ tiếng Việt + Anh)
