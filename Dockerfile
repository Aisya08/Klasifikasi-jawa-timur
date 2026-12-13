FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_PORT=8069 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY sample_jatim_5kelas.geojson .
COPY batas_daratan_jatim.geojson .
COPY sentinel2_jatim_8a_11_4.tif .
COPY train_model_jatim.py .
COPY gee_jatim_sentinel2.js .

EXPOSE 8069

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl --fail http://localhost:8069/_stcore/health || exit 1

CMD ["streamlit", "run", "app.py", "--server.port=8069", "--server.address=0.0.0.0", "--server.headless=true", "--browser.gatherUsageStats=false"]
