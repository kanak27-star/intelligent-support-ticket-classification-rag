# Intelligent Support Ticket Classification with RAG

An AI-powered support ticket classification system that combines traditional machine learning, semantic search, and Large Language Models (LLMs) to categorize customer support tickets and generate contextual explanations.

## Overview

Customer support teams receive large volumes of tickets that need to be categorized and routed efficiently. This project automates ticket categorization and provides additional context through retrieval-augmented generation (RAG).

The system classifies tickets into five categories:

- Account
- Billing
- Fraud
- General Inquiry
- Technical

Along with classification, it retrieves semantically similar historical tickets and uses their context to generate explanations and suggested next actions.

## Key Features

- **Automated Classification:** Classifies incoming support tickets into five predefined categories using a TF-IDF-based machine learning pipeline.
- **Semantic Search:** Generates text embeddings using Sentence Transformers and retrieves similar historical tickets using FAISS.
- **RAG-Based Explanations:** Uses retrieved ticket context with a Groq-powered LLM to explain predictions and suggest possible next actions.
- **Batch Classification:** Processes multiple tickets through CSV upload and provides downloadable classification results.
- **REST API:** FastAPI backend exposing classification, batch processing, RAG explanation, and health endpoints.
- **Web Interface:** Flask-based frontend for interacting with the classification and RAG functionality.

## Technology Stack

| Component | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn, TF-IDF |
| Embeddings | Sentence Transformers, all-MiniLM-L6-v2 |
| Vector Search | FAISS |
| LLM Integration | Groq API |
| Backend | FastAPI |
| Frontend | Flask, HTML, CSS, JavaScript |
| Data Processing | Pandas, NumPy |
| Model Persistence | Pickle |

## System Architecture

1. **Input:** A user submits a support ticket through the web interface or API.
2. **Classification:** The TF-IDF-based machine learning pipeline predicts the ticket category.
3. **Embedding:** The Sentence Transformer generates a semantic embedding of the ticket.
4. **Retrieval:** FAISS searches for similar historical tickets in the vector index.
5. **Generation:** The retrieved context and classification result are passed to the Groq LLM.
6. **Output:** The application presents the predicted category, confidence, similar tickets, and generated explanation.

## Project Structure

```text
Intelligent-Support-Ticket-Classification-with-RAG/
├── data/
│   ├── raw/
│   ├── processed/
│   └── embeddings/
├── docs/
├── flask_app/
│   ├── static/
│   └── templates/
├── models/
│   └── twitter_classifier.pkl
├── notebooks/
├── results/
├── src/
│   ├── api/
│   ├── preprocessing/
│   ├── rag/
│   └── utils/
├── tests/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/kanak27-star/intelligent-support-ticket-classification-rag.git
cd intelligent-support-ticket-classification-rag
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root and configure the required settings.

At minimum, configure your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key
```

Never commit your actual `.env` file or API keys.

### 5. Start the FastAPI backend

Open a terminal in the project root:

```bash
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

API documentation:

`http://127.0.0.1:8000/docs`

### 6. Start the Flask frontend

Open another terminal, activate the virtual environment, and run:

```bash
python flask_app/app.py
```

Open the application:

`http://localhost:5000`

## API Functionality

The FastAPI backend provides endpoints for:

- Ticket classification
- Batch ticket classification
- RAG-based explanations
- Application health checks
- Metrics

Refer to the interactive API documentation at `/docs` for available routes and request schemas.

## Current Implementation and Limitations

- The active ticket classifier uses a TF-IDF-based traditional machine learning pipeline.
- Sentence Transformers are used for semantic retrieval, not as the active ticket classification model.
- FAISS provides vector similarity search over the available historical ticket embeddings.
- The Transformer classification model is not currently configured as an active classifier.
- The ensemble option currently falls back to the baseline classifier.
- Classification examples have been manually tested, but comprehensive independent evaluation is still required before making overall accuracy claims.
- The application currently runs locally; a public production deployment is not included.

## Future Improvements

- Train and integrate a dedicated Transformer-based classification model.
- Implement and evaluate a genuine ensemble classification approach.
- Conduct comprehensive model evaluation using held-out test data.
- Improve confidence calibration and ambiguous-ticket handling.
- Deploy the application and add production monitoring.
- Expand the historical ticket dataset and retrieval evaluation.

## License

This project is available for educational and portfolio purposes. Add an appropriate open-source license before redistributing it.
