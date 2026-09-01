FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CHROMA_DIR=/app/chroma_db_bailian

WORKDIR /app

# 先单独安装依赖，业务代码变更时可复用 Docker 缓存。
COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

# API 运行文件 + 可选的向量库重建脚本。
COPY api.py index.html build_vector_store.py model_provider.py ./

RUN addgroup --system app && \
    adduser --system --ingroup app app && \
    mkdir -p /app/chroma_db_bailian /app/docs && \
    chown -R app:app /app

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
