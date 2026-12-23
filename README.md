# Intelligent Support Ticket Classification with RAG

**Live Application:** https://intelligent-support-ticket-tyip.onrender.com

An AI-powered support ticket classification system that automatically analyzes customer complaints, categorizes them into five support categories, and provides confidence scores and human-readable explanations.

The project combines traditional Machine Learning, transformer-based NLP, and Retrieval-Augmented Generation (RAG) to make support ticket triage more efficient and explainable.

## Key Features

- **Automated Ticket Classification:** Classifies customer support tickets into predefined categories.
- **Multiple ML Models:** Supports TF-IDF with Logistic Regression, DistilBERT, and an ensemble approach.
- **Confidence Scoring:** Provides prediction confidence and flags uncertain tickets for human review.
- **RAG-Based Explanations:** Retrieves relevant historical ticket context and generates explanations using an LLM.
- **Batch Processing:** Supports CSV-based bulk ticket classification.
- **Export Results:** Allows users to download classification results.
- **Classification History:** Maintains a history of processed tickets in the Flask interface.
- **Monitoring:** Includes Prometheus metrics and structured logging.

## Ticket Categories

The system classifies tickets into five categories:

1. Account
2. Billing
3. Fraud
4. General Inquiry
5. Technical

## System Architecture

The application follows a modular architecture:

1. **Flask Frontend:** Provides the user interface for submitting tickets and viewing results.
2. **FastAPI Backend:** Handles API requests and classification workflows.
3. **Text Preprocessing:** Cleans and prepares ticket text for model inference.
4. **ML Classification:** Uses the selected model to predict the ticket category.
5. **Confidence Evaluation:** Calculates prediction confidence and determines whether human review is needed.
6. **RAG Pipeline:** Retrieves relevant historical ticket information from the vector database.
7. **LLM Explanation:** Uses Groq's Llama 3.1 to generate human-readable explanations when the RAG pipeline is available.

## Technology Stack

| Component | Technologies |
|---|---|
| Language | Python |
| Backend | FastAPI, Uvicorn |
| Frontend | Flask, HTML5, CSS3, Bootstrap, Jinja2 |
| Demo Interface | Streamlit |
| Machine Learning | Scikit-learn, Logistic Regression, TF-IDF |
| Deep Learning | PyTorch, Hugging Face Transformers, DistilBERT |
| Data Processing | Pandas, NumPy, NLTK, SciPy |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector Databases | ChromaDB, FAISS |
| LLM Integration | Groq API, Llama 3.1 8B |
| API Communication | REST API, JSON, Requests |
| Monitoring | Prometheus, structured JSON logging |
| Deployment | Render, Gunicorn |
| Development Tools | Git, GitHub, python-dotenv |

## Model Performance

The following are the reported results from local model evaluation:

| Model | Accuracy | Macro F1-Score |
|---|---:|---:|
| TF-IDF + Logistic Regression | 97.24% | 97.25% |
| DistilBERT | 99.80% | 99.80% |
| Ensemble Model | ~99.90% | ~99.90% |

*These metrics represent local evaluation results and are not a guarantee of production performance.*

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/v1/classify` | Classifies an individual ticket |
| POST | `/api/v1/classify/batch_fast` | Performs fast batch classification |
| POST | `/api/v1/classify/batch` | Performs batch classification |
| POST | `/api/v1/rag/explain` | Generates a RAG-based explanation |
| GET | `/api/v1/health` | Checks API health |
| GET | `/api/v1/metrics` | Exposes Prometheus metrics |

## Example API Request

```json
{
  "text": "Someone used my credit card without my permission.",
  "model_type": "ensemble",
  "return_details": true
}
```

## Example API Response

```json
{
  "category": "Fraud",
  "confidence": 0.995,
  "needs_review": false,
  "model_used": "ensemble"
}
```

## Project Structure

```text
Intelligent-Support-Ticket-Classification-with-RAG/
│
├── flask_app/
│   ├── app.py
│   └── templates/
│       ├── base.html
│       ├── batch.html
│       ├── index.html
│       └── rag.html
│
├── src/
│   ├── api/
│   ├── models/
│   ├── rag/
│   └── ui/
│       └── streamlit_app.py
│
├── data/
├── models/
├── tests/
├── requirements.txt
├── requirements-render.txt
├── README.md
└── .gitignore
```

## Local Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/kanak27-star/intelligent-support-ticket-classification-rag.git
cd intelligent-support-ticket-classification-rag
```

### 2. Create and activate a virtual environment

**Windows:**

```powershell
python -m venv venv
venv\Scripts\activate
```

**Linux/macOS:**

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

### 5. Start the FastAPI backend

From the project root:

```bash
python -m src.api.main
```

### 6. Start the Flask frontend

Open another terminal:

```powershell
cd flask_app
$env:API_BASE_URL="http://localhost:8000/api/v1"
$env:SECRET_KEY="your-secure-generated-secret"
python app.py
```

The Flask application will be available at:

```text
http://localhost:5000
```

### 7. Run the Streamlit interface (optional)

From the project root:

```bash
streamlit run src/ui/streamlit_app.py
```

## Deployment

The application is deployed on Render using separate frontend and backend services.

**Frontend:**
- Flask application served using Gunicorn.
- Configured to communicate with the FastAPI backend through the `API_BASE_URL` environment variable.

**Backend:**
- FastAPI application served using Uvicorn.
- Uses a lightweight deployment configuration for Render's free-tier memory constraints.

**Frontend environment variables:**

```env
API_BASE_URL=your_backend_api_base_url
SECRET_KEY=your_secure_generated_secret
```

## Deployment Limitations

To operate within the memory constraints of the free-tier deployment:

- The deployed backend uses the lightweight baseline classification model.
- Transformer-based inference is disabled in the free-tier configuration.
- Local Sentence Transformer-based RAG retrieval is not loaded.
- Full local RAG and LLM functionality requires the corresponding models, dependencies, and API configuration.

The complete project supports the broader ML and RAG architecture when run in an environment with sufficient resources.

## Future Improvements

- Deploy transformer and RAG components on scalable infrastructure.
- Add user authentication and role-based access.
- Introduce persistent classification history.
- Add human feedback collection and model retraining.
- Integrate Grafana dashboards for monitoring.
- Expand automated testing and CI/CD workflows.

## License

This project is developed for educational and research purposes.

## Acknowledgements

- Hugging Face
- Groq
- ChromaDB
- FastAPI
- Flask
- Scikit-learn
- Render
