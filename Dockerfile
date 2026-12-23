FROM python:3.11-slim

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential g++ libgl1 libgomp1 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt setup.py ./
COPY cpp_core/ ./cpp_core/
RUN pip install --no-cache-dir -r requirements.txt && python setup.py build_ext --inplace

COPY . .
EXPOSE 8000
CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]