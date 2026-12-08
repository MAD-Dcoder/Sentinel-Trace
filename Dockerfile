FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Dependências nativas mínimas para OpenCV / OpenVINO em Linux CPU
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

COPY main.py .
COPY config/ ./config/
COPY core/ ./core/
COPY dashboard/ ./dashboard/
COPY db/database.py ./db/database.py
COPY pipeline/ ./pipeline/
COPY utils/ ./utils/

RUN mkdir -p /app/data /app/casos /app/db /app/models

EXPOSE 8501

CMD ["python", "main.py", "--rede"]
