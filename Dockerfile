FROM python:3.12-slim-bookworm AS core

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

COPY app.py ./
COPY setmap/ ./setmap/
COPY scripts/ ./scripts/

USER setmap
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3).close()"]
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]

FROM core AS ai

USER root
COPY requirements-ai.txt ./
RUN python -m pip install -r requirements-ai.txt \
    && install -d -o setmap -g setmap /app/models
USER setmap
RUN python -m scripts.setup_model
