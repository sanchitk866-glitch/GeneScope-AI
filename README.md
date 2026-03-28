# GeneScope AI 🧬

A production-grade, full-stack bioinformatics application that classifies DNA sequences (A, T, C, G) into functional categories using Deep Learning.

## Architecture Highlights
- **ML Framework**: PyTorch (CNN and LSTM support)
- **Backend API**: FastAPI + Pydantic
- **Frontend**: Streamlit
- **Modularity**: Fully configurable via `config.yaml`
- **Testing**: Comprehensive Pytest suite

---

## 🚀 Setup & Installation

**Prerequisites:** Python 3.10+

```bash
# Clone and enter directory
cd genescope_ai

# Setup virtual environment
python -m venv venv
# On Windows
venv\Scripts\activate
# On macOS/Unix
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## 🧠 Training the Model

The model needs to be trained on the dummy dataset before serving predictions.

```bash
# Train the model with default config values
python cli.py train

# Train with overridden parameters
python cli.py train --override-epochs 15 --override-dataset-size 2000
```
*(This command generates data, trains the model, and saves weights to the `models/` dir).*

---

## ⚙️ Running the Application

### 1. Start the Backend API (FastAPI)
```bash
uvicorn api.main:app --reload
```
API Documentation will be available at: http://localhost:8000/docs.

### 2. Start the Frontend (Streamlit)
*Open a new terminal session, activate the `venv` again, and run:*
```bash
streamlit run frontend/app.py
```
This will open the UI in your default browser at http://localhost:8501.

---

## 🛠️ CLI Usage

You can also predict sequences quickly via the command line interface:

```bash
python cli.py predict "ATTCGCGCATATAGCCT"
```

## 🐳 Docker Deployment

To build and run GeneScope API using Docker:

```bash
docker build -t genescope-api .
docker run -p 8000:8000 genescope-api
```
