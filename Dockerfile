FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install application dependencies
COPY requirements-docker.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-docker.txt

# Copy application source code
COPY app.py .
COPY src/ ./src/
COPY reports/ ./reports/

# Configure Hugging Face model downloads
ENV HF_HOME=/tmp/huggingface
ENV PYTHONUNBUFFERED=1

# Streamlit configuration
EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
