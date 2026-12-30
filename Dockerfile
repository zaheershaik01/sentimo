# ---------- 1. Build the React frontend ----------
FROM node:22-alpine AS web
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ---------- 2. Python API that also serves the built frontend ----------
FROM python:3.12-slim
# Hugging Face Spaces runs containers as user 1000 (harmless elsewhere)
RUN useradd -m -u 1000 user
WORKDIR /app
ENV STATIC_DIR=/app/static \
    DATABASE_URL=sqlite:////app/data/sentiment.db \
    NLTK_DATA=/app/nltk_data \
    PYTHONUNBUFFERED=1 \
    MALLOC_ARENA_MAX=2

COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
 && python -c "import nltk; [nltk.download(p, download_dir='/app/nltk_data') for p in ('punkt', 'punkt_tab', 'stopwords', 'wordnet')]"

# backend/ includes models/: the DNN (.h5), the Boosted Rules (.json) and the int8 SBERT model,
# which is stored in two parts because of GitHub's 100 MB file limit
COPY backend/ ./
RUN cat models/sbert/model.onnx.part0 models/sbert/model.onnx.part1 > models/sbert/model.onnx \
 && rm models/sbert/model.onnx.part*
COPY --from=web /web/dist ./static
RUN mkdir -p /app/data && chown -R user:user /app
USER user

EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
