# Use official Python runtime as a parent image
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install dependencies needed for some Python packages (like PyTorch and building wheels)
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc g++ build-essential libffi-dev \
    && rm -rf /var/lib/apt/lists/*
    
# Copy requirements file
COPY requirements.txt .

# Install dependencies (Install Torch CPU explicitly to save container space unless GPU needed)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY . .

# Expose port 8000 for FastAPI and 8501 for Streamlit
EXPOSE 8000
EXPOSE 8501

# Default command to run the backend API
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
