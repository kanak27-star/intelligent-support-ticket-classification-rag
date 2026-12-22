# Intelligent Support Ticket Classification with RAG

An AI-powered support ticket classification system that combines traditional machine learning, semantic search, and Large Language Models (LLMs) to help automate customer support ticket triage.

The system classifies incoming tickets into five categories, retrieves semantically similar historical tickets using FAISS, and generates contextual explanations and suggested next actions using the Groq API.

## Key Features

- **Automatic Ticket Classification:** Categorizes support tickets into five categories using a TF-IDF-based machine learning classifier.
- **Semantic Search:** Uses Sentence Transformers (`all-MiniLM-L6-v2`) to generate embeddings and FAISS for similarity-based retrieval.
- **RAG-Based Explanations:** Retrieves relevant historical tickets and provides them as context to an LLM for explanations and suggested actions.
- **Batch Classification:** Processes multiple tickets through CSV upload and exports classification results.
- **Confidence-Based Review:** Identifies predictions that may require manual review.
- **REST API:** FastAPI backend exposing classification, RAG, and related endpoints.
- **Web Interface:** Flask frontend for individual ticket classification, RAG explanations, and batch processing.

## Ticket Categories

| Category | Description |
|---|---|
| Account | Login, password, and account access issues |
| Billing | Payments, refunds, subscriptions, and charges |
| Fraud | Unauthorized transactions and suspicious activity |
| Technical | Application errors and technical problems |
| General Inquiry | General questions and information requests |

## Technology Stack

| Component | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn, TF-IDF |
| Embeddings | Sentence Transformers |
| Vector Search | FAISS |
| LLM Integration | Groq API |
| Backend | FastAPI |
| Frontend | Flask, HTML, CSS |
| Data Processing | Pandas, NumPy |
| Model Persistence | Pickle |

## System Architecture

```text
              Incoming Support Ticket
                       |
                       v
             FastAPI Classification API
                       |
                       v
              TF-IDF Classifier
                       |
                       v
             Predicted Category
                       |
                       v
          Sentence Transformer Embeddings
                       |
                       v
                FAISS Retrieval
                       |
                       v
          Similar Historical Support Tickets
                       |
                       v
             Groq LLM Integration
                       |
                       v
          Contextual Explanation and
               Suggested Actions
                       |
                       v
                Flask Frontend
```

## Project Structure

```text
.
├── data/
│   ├── raw/
│   ├── processed/
│   └── embeddings/
├── docs/
├── flask_app/
│   ├── static/
│   ├── templates/
│   └── app.py
├── models/
│   └── twitter_classifier.pkl
├── notebooks/
├── results/
├── src/
│   ├── api/
│   ├── deployment/
│   ├── ingestion/
│   ├── mlops/
│   ├── models/
│   ├── preprocessing/
│   ├── rag/
│   ├── ui/
│   └── utils/
├── tests/
├── requirements.txt
└── setup.py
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

Activate it:

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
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

Replace the placeholder with your own Groq API key.

Do not commit your `.env` file or expose your API key publicly.

### 5. Prepare the RAG components

The FAISS index and embedding files are generated artifacts and are not included in the Git repository.

Prepare the required ticket data and generate the embeddings and FAISS index using the preprocessing and indexing scripts in `src/preprocessing/` and `src/rag/`.

The embedding model used is:

```text
sentence-transformers/all-MiniLM-L6-v2
```

### 6. Start the FastAPI backend

Open a terminal in the project root:

```bash
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### 7. Start the Flask frontend

Open another terminal, activate the virtual environment, and run:

```bash
python flask_app/app.py
```

Open the application:

```text
http://localhost:5000
```

## Machine Learning and RAG Workflow

**Classification**

The baseline classifier uses TF-IDF text features and a traditional machine learning model to predict the support ticket category.

**Semantic Retrieval**

Sentence Transformers converts ticket text into dense vector embeddings. FAISS searches the vector index to retrieve semantically similar historical tickets.

**LLM Explanation**

The retrieved tickets and classification context are passed to a Groq-powered LLM, which generates a human-readable explanation and suggests possible next actions.

The classifier and the RAG retrieval component serve different purposes: the classifier predicts the category, while semantic retrieval provides relevant context for the explanation.

## Current Implementation and Limitations

- The working classification pipeline uses the TF-IDF-based baseline model.
- A separate Transformer classifier is not currently configured with a trained model.
- The Ensemble option uses the available baseline classifier as a fallback.
- RAG retrieval uses Sentence Transformers and FAISS.
- LLM explanations require a valid Groq API key.
- The generated FAISS index and embedding files must be prepared separately.
- The project has undergone manual functional testing, but the test cases are not a substitute for a comprehensive evaluation on an independent held-out dataset.
- This is a portfolio and development project, not a production-validated support platform.

## Future Improvements

- Train and integrate a dedicated Transformer-based classifier.
- Implement and evaluate a genuine ensemble classification approach.
- Perform comprehensive evaluation using independent test data.
- Improve confidence calibration and human-review workflows.
- Add automated testing and continuous integration.
- Improve deployment and monitoring workflows.

