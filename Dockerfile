FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api ./api
COPY preprocessing ./preprocessing
COPY models/pose_landmarker_full.task ./models/pose_landmarker_full.task
COPY models/pushup_model ./models/pushup_model
COPY models/squat_model ./models/squat_model

EXPOSE 8000
CMD ["python", "api/server.py"]
