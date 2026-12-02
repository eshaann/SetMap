FROM python:3.12-slim-bookworm AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    TF_NUM_INTRAOP_THREADS=2 \
    TF_NUM_INTEROP_THREADS=2

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 setmap

WORKDIR /app
COPY requirements.txt ./
RUN python -m pip install -r requirements.txt
COPY requirements-recognition.txt ./
RUN python -m pip install -r requirements-recognition.txt \
    && install -d -o setmap -g setmap /home/setmap/.cache/setmap/recognition

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3).close()"]
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]

FROM base AS core
COPY app.py ./
COPY setmap/ ./setmap/
COPY scripts/ ./scripts/
COPY .streamlit/ ./.streamlit/
USER setmap
ENV NUMBA_CACHE_DIR=/tmp/setmap-numba

FROM base AS ai
COPY requirements-ai.txt ./
RUN python -m pip install pip==25.3 \
    && python -m pip install --resume-retries 5 -r requirements-ai.txt \
    && install -d -o setmap -g setmap /app/models

# Keep the model and runtime cached when recognition or UI source files change.
COPY setmap/__init__.py setmap/ai_model.py ./setmap/
COPY scripts/setup_model.py ./scripts/
USER setmap
ENV NUMBA_CACHE_DIR=/tmp/setmap-numba
RUN python -m scripts.setup_model
COPY setmap/similarity.py ./setmap/
COPY scripts/setup_embeddings.py ./scripts/
RUN python -m scripts.setup_embeddings
COPY --from=core /app/ /app/
