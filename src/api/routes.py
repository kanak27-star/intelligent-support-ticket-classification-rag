"""
API routes for ticket classification – uses trained models with LLM fallback and RAG.
Includes monitoring, robust error handling, explicit type conversion, and fast batch endpoint.
"""
import os
import time
import uuid
import json
import traceback
from fastapi import APIRouter, HTTPException, status, Body
from src.api.database import save_ticket, update_review, get_tickets, get_analytics
from fastapi.responses import Response
from typing import List, Optional
from pathlib import Path
import numpy as np
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

from src.api.schemas import (
    ClassifyRequest,
    RagExplainRequest,
    ClassifyResponse,
    BatchClassifyRequest,
    BatchClassifyResponse,
    HealthResponse,
    BatchFastRequest,
    BatchFastResponse,
)
from src.api.classifier import ProductionTicketClassifier, EnsembleTicketClassifier
from src.rag.retriever import TicketRetriever
from src.rag.llm_fallback import LLMFallback
from src.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(tags=["tickets"])

# ------------------------------------------------------------------
# Prometheus metrics
# ------------------------------------------------------------------
REQUEST_COUNT = Counter(
    'ticket_classification_requests_total',
    'Total classification requests',
    ['model_type', 'category', 'fraud']
)
REQUEST_LATENCY = Histogram(
    'ticket_classification_latency_seconds',
    'Request latency',
    ['model_type']
)
FRAUD_COUNT = Counter(
    'fraud_detected_total',
    'Total fraud detections'
)
RAG_REQUEST_COUNT = Counter(
    'rag_requests_total',
    'Total RAG /explain requests',
    ['model_type', 'category']
)
RAG_LATENCY = Histogram(
    'rag_latency_seconds',
    'RAG endpoint latency',
    ['model_type']
)

# ------------------------------------------------------------------
# Global model instances
# ------------------------------------------------------------------
baseline_model = None
transformer_model = None
ensemble_model = None
retriever = None
llm_explainer = None


def init_models():
    """Initialize all models once at startup."""
    global baseline_model, transformer_model, ensemble_model, retriever, llm_explainer

    if os.getenv("RENDER_FREE_MODE", "").lower() == "true":
        project_root = Path(__file__).resolve().parents[2]
        baseline_path = project_root / "models" / "saved" / "baseline"

        try:
            baseline_model = ProductionTicketClassifier(
                baseline_path,
                model_type="baseline",
                use_llm_fallback=False,
            )
            logger.info("Free mode: baseline classifier loaded")
        except Exception as e:
            baseline_model = None
            logger.exception("Baseline model failed to load: %s", e)

        transformer_model = None
        ensemble_model = baseline_model

        try:
            retriever = TicketRetriever(lightweight=True)
            logger.info("Free mode: lightweight TF-IDF retrieval enabled")
        except Exception as e:
            retriever = None
            logger.exception("Free-mode retrieval initialization failed: %s", e)

        llm_explainer = LLMFallback()
        logger.warning("Free mode: BERT classifier disabled")
        return

    project_root = Path(__file__).resolve().parents[2]
    baseline_path = project_root / "models" / "saved" / "baseline"
    transformer_path = project_root / "models" / "saved" / "transformer"

    logger.info(f"Looking for baseline model at: {baseline_path}")
    logger.info(f"Looking for transformer model at: {transformer_path}")

    try:
        baseline_model = ProductionTicketClassifier(baseline_path, model_type="baseline")
        logger.info("Baseline model loaded")
    except Exception as e:
        logger.error(f"Failed to load baseline model: {e}")

    try:
        transformer_model = ProductionTicketClassifier(transformer_path, model_type="transformer")
        logger.info("Transformer model loaded")
    except Exception as e:
        logger.error(f"Failed to load transformer model: {e}")

    if baseline_model and transformer_model:
        try:
            ensemble_model = EnsembleTicketClassifier(baseline_path, transformer_path)
            logger.info("Ensemble model created")
        except Exception as e:
            logger.error(f"Failed to create ensemble: {e}")
    else:
        if baseline_model:
            ensemble_model = baseline_model
            logger.info("Using available baseline model as ensemble fallback")
        elif transformer_model:
            ensemble_model = transformer_model
            logger.info("Using available transformer model as ensemble fallback")

    # Initialize retriever (Chroma)
    try:
        retriever = TicketRetriever()
        logger.info("Retriever initialized")
    except Exception as e:
        logger.warning(f"Could not initialize retriever: {e}")

    # Initialize LLM explainer
    try:
        llm_explainer = LLMFallback()
        if not llm_explainer.is_available():
            logger.warning("LLM explainer not available (missing API key)")
        else:
            logger.info("LLM explainer initialized")
    except Exception as e:
        logger.warning(f"Could not initialize LLM explainer: {e}")


def get_classifier(model_type: str):
    """Return the requested classifier instance."""
    if model_type == "baseline":
        if baseline_model is None:
            raise ValueError("Baseline model not available")
        return baseline_model
    elif model_type == "transformer":
        if transformer_model is None:
            raise ValueError("Transformer model not available")
        return transformer_model
    elif model_type == "ensemble":
        if ensemble_model is None:
            if baseline_model:
                logger.warning("Ensemble not available, using baseline")
                return baseline_model
            raise ValueError("Ensemble model not available")
        return ensemble_model
    else:
        raise ValueError(f"Unknown model_type: {model_type}")



def predict_automatically(text, confidence_threshold=0.65, use_llm_fallback=True):
    """Select the highest-confidence prediction from available distinct models."""
    candidates = [
        ("baseline", baseline_model),
        ("transformer", transformer_model),
        ("ensemble", ensemble_model),
    ]

    predictions = []
    used_instances = set()

    for name, model in candidates:
        if model is None or id(model) in used_instances:
            continue

        used_instances.add(id(model))

        try:
            result = model.predict(
                text,
                return_details=True,
                allow_llm_fallback=False,
                confidence_threshold=confidence_threshold,
            )
            category, confidence, needs_review, model_used = result

            predictions.append({
                "name": name,
                "model": model,
                "category": str(category),
                "confidence": float(confidence),
                "needs_review": bool(needs_review),
                "model_used": str(model_used),
            })
        except Exception as error:
            logger.warning("%s prediction failed: %s", name, error)

    if not predictions:
        raise ValueError("No classification model is currently available.")

    best = max(predictions, key=lambda item: item["confidence"])

    if use_llm_fallback and best["confidence"] < confidence_threshold:
        try:
            result = best["model"].predict(
                text,
                return_details=True,
                allow_llm_fallback=True,
                confidence_threshold=confidence_threshold,
            )
            category, confidence, needs_review, model_used = result
            return (
                str(category),
                float(confidence),
                bool(needs_review),
                str(model_used),
                best["name"],
            )
        except Exception as error:
            logger.warning("LLM fallback failed: %s", error)

    return (
        best["category"],
        best["confidence"],
        best["needs_review"],
        best["model_used"],
        best["name"],
    )


def log_request(request_id, model_type, category, confidence, latency, needs_review, fraud, llm_fallback_used):
    """Structured logging for monitoring."""
    log_entry = {
        "event": "classification",
        "request_id": request_id,
        "model_type": model_type,
        "category": category,
        "confidence": confidence,
        "latency_ms": round(latency * 1000, 2),
        "needs_review": needs_review,
        "fraud": fraud,
        "llm_fallback_used": llm_fallback_used,
    }
    logger.info(json.dumps(log_entry))


# ------------------------------------------------------------------
# Classification endpoints
# ------------------------------------------------------------------
@router.post(
    "/classify",
    response_model=ClassifyResponse,
    status_code=status.HTTP_200_OK,
    summary="Classify a single ticket",
)
async def classify_ticket(request: ClassifyRequest) -> ClassifyResponse:
    start_time = time.time()
    request_id = str(uuid.uuid4())[:8]

    try:
        category, confidence, needs_review, model_used, selected_model = predict_automatically(
            request.text,
            request.confidence_threshold,
            request.use_llm_fallback,
        )

        latency = time.time() - start_time
        fraud = category == "Fraud"

        if fraud:
            FRAUD_COUNT.inc()

        REQUEST_COUNT.labels(
            model_type="auto", category=category, fraud=str(fraud)
        ).inc()
        REQUEST_LATENCY.labels(model_type="auto").observe(latency)

        log_request(
            request_id, "auto", category, confidence, latency,
            needs_review, fraud, model_used == "llm"
        )

        ticket_id = str(uuid.uuid4())
        save_ticket(
            ticket_id=ticket_id,
            ticket_text=request.text,
            category=category,
            confidence=float(confidence),
            explanation=None,
            customer_reply=None,
        )

        return ClassifyResponse(
            category=category,
            confidence=confidence,
            needs_review=needs_review,
            model_used=selected_model,
        )

    except Exception as error:
        logger.error("Request %s failed: %s\\n%s", request_id, error, traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(error))


@router.post(
    "/classify/batch_fast",
    response_model=BatchFastResponse,
    status_code=status.HTTP_200_OK,
    summary="Fast batch classification (single API call)",
)
async def classify_batch_fast(request: BatchFastRequest) -> BatchFastResponse:
    request_id = str(uuid.uuid4())[:8]
    responses = []

    try:
        for text in request.texts:
            try:
                category, confidence, needs_review, model_used, selected_model = predict_automatically(
                    text,
                    request.confidence_threshold,
                    request.use_llm_fallback,
                )
                responses.append(ClassifyResponse(
                    category=category,
                    confidence=confidence if request.return_details else None,
                    needs_review=needs_review if request.return_details else None,
                    model_used=selected_model if request.return_details else None,
                ))
            except Exception as error:
                logger.warning("Batch item failed: %s", error)
                responses.append(ClassifyResponse(
                    category="Error",
                    confidence=0.0,
                    needs_review=True,
                    model_used="error",
                ))

        logger.info("Automatic batch %s: %s tickets processed", request_id, len(request.texts))
        return BatchFastResponse(results=responses)

    except Exception as error:
        logger.error("Batch fast %s error: %s", request_id, error)
        raise HTTPException(status_code=500, detail=str(error))


@router.post(
    "/classify/batch",
    response_model=BatchClassifyResponse,
    status_code=status.HTTP_200_OK,
    summary="Classify multiple tickets (legacy)",
)
async def classify_tickets_batch(request: BatchClassifyRequest) -> BatchClassifyResponse:
    results = []
    for ticket_req in request.tickets:
        start = time.time()
        rid = str(uuid.uuid4())[:8]
        try:
            classifier = get_classifier(ticket_req.model_type)
            if ticket_req.return_details:
                category, confidence, needs_review, model_used = classifier.predict(
                    ticket_req.text,
                    return_details=True,
                    allow_llm_fallback=ticket_req.use_llm_fallback,
                    confidence_threshold=ticket_req.confidence_threshold
                )
                category = str(category)
                confidence = float(confidence) if confidence is not None else None
                needs_review = bool(needs_review) if needs_review is not None else None
                model_used = str(model_used) if model_used is not None else None
            else:
                category = classifier.predict(
                    ticket_req.text,
                    return_details=False,
                    allow_llm_fallback=ticket_req.use_llm_fallback,
                    confidence_threshold=ticket_req.confidence_threshold
                )
                confidence = None
                needs_review = None
                model_used = None
                category = str(category)

            latency = time.time() - start
            fraud = (category == "Fraud")
            if fraud:
                FRAUD_COUNT.inc()
            REQUEST_COUNT.labels(model_type=ticket_req.model_type, category=category, fraud=str(fraud)).inc()
            REQUEST_LATENCY.labels(model_type=ticket_req.model_type).observe(latency)
            log_request(rid, ticket_req.model_type, category, confidence, latency, needs_review, fraud, (model_used == "llm"))

            if ticket_req.return_details:
                results.append(ClassifyResponse(
                    category=category,
                    confidence=confidence,
                    needs_review=needs_review,
                    model_used=model_used,
                ))
            else:
                results.append(ClassifyResponse(category=category))
        except Exception as e:
            logger.error(f"Batch item {rid} failed: {e}")
            results.append(ClassifyResponse(category="Error", confidence=0.0, needs_review=True, model_used="error"))
    return BatchClassifyResponse(results=results)


# ------------------------------------------------------------------
# RAG endpoint
# ------------------------------------------------------------------
@router.post(
    "/rag/explain",
    response_model=dict,
    status_code=status.HTTP_200_OK,
    summary="Explain classification with similar tickets",
)
async def rag_explain(request: RagExplainRequest):
    start_time = time.time()
    request_id = str(uuid.uuid4())[:8]
    try:
        # Run all available models internally and select the highest-confidence prediction.
        model_candidates = [
            ("baseline", baseline_model),
            ("transformer", transformer_model),
            ("ensemble", ensemble_model),
        ]

        predictions = []
        used_instances = set()

        for model_name, model_instance in model_candidates:
            if model_instance is None or id(model_instance) in used_instances:
                continue

            used_instances.add(id(model_instance))

            try:
                result = model_instance.predict(
                    request.text,
                    return_details=True,
                    allow_llm_fallback=False,
                    confidence_threshold=request.confidence_threshold
                )

                model_category, model_confidence, model_review, model_label = result

                predictions.append({
                    "name": model_name,
                    "category": str(model_category),
                    "confidence": float(model_confidence),
                    "needs_review": bool(model_review),
                    "model_used": str(model_label),
                })

            except Exception as model_error:
                logger.warning(
                    f"{model_name} prediction failed for {request_id}: {model_error}"
                )

        if not predictions:
            raise ValueError("No classification model is currently available.")

        best_prediction = max(
            predictions,
            key=lambda prediction: prediction["confidence"]
        )

        category = best_prediction["category"]
        confidence = best_prediction["confidence"]
        needs_review = best_prediction["needs_review"]
        selected_model = best_prediction["name"]
        model_used = best_prediction["model_used"]

        similar_tickets = []
        if retriever:
            try:
                similar_tickets = retriever.retrieve(
                    request.text,
                    top_k=request.top_k,
                    score_threshold=request.similarity_threshold
                )
            except Exception as e:
                logger.warning(f"Retrieval failed for {request_id}: {e}")

        explanation = None
        customer_reply = None

        if llm_explainer and llm_explainer.is_available():
            try:
                explanation = llm_explainer.explain_prediction(
                    request.text, category, similar_tickets
                )
                customer_reply = llm_explainer.generate_customer_reply(
                    request.text, category, similar_tickets
                )
            except Exception as e:
                logger.warning(f"LLM generation failed for {request_id}: {e}")
                explanation = "LLM explanation temporarily unavailable."
                customer_reply = "Customer reply draft temporarily unavailable."
        else:
            customer_reply = (
                "Customer reply draft unavailable. Check the Groq API configuration."
            )

        similar_formatted = []
        for t in similar_tickets:
            similar_formatted.append({
                "score": float(t.get("score", 0)),
                "category": str(t.get("metadata", {}).get("category", "unknown")),
                "text_preview": str(t.get("metadata", {}).get("clean_text", "")[:200]),
            })

        latency = time.time() - start_time
        RAG_REQUEST_COUNT.labels(model_type=request.model_type, category=category).inc()
        RAG_LATENCY.labels(model_type=request.model_type).observe(latency)
        logger.info(json.dumps({
            "event": "rag_explain",
            "request_id": request_id,
            "model_type": request.model_type,
            "category": category,
            "confidence": confidence,
            "latency_ms": round(latency * 1000, 2),
        }))

        ticket_id = str(uuid.uuid4())

        response_data = {
            "ticket_id": ticket_id,
            "selected_model": str(selected_model),
            "classification": {
                "category": str(category),
                "confidence": float(confidence),
                "needs_review": bool(needs_review),
                "model_used": str(model_used),
            },
            "similar_tickets": similar_formatted,
            "explanation": str(explanation) if explanation else "No explanation available.",
            "customer_reply": str(customer_reply) if customer_reply else "No customer reply draft available.",
        }
        save_ticket(
            ticket_id=ticket_id,
            ticket_text=request.text,
            category=category,
            confidence=confidence,
            explanation=response_data["explanation"],
            customer_reply=response_data["customer_reply"],
        )
        return response_data
    except Exception as e:
        logger.error(f"RAG explain error {request_id}: {e}\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=str(e))


# ------------------------------------------------------------------
# Metrics and health
# ------------------------------------------------------------------
@router.post("/tickets/{ticket_id}/review")
async def review_ticket(ticket_id: str, payload: dict = Body(...)):
    decision = str(payload.get("decision", "")).lower().strip()
    reply = str(payload.get("customer_reply", "")).strip()

    if decision not in ("approved", "rejected"):
        raise HTTPException(status_code=400, detail="Invalid review decision.")

    if decision == "approved" and not reply:
        raise HTTPException(status_code=400, detail="Approved reply cannot be empty.")

    if not update_review(ticket_id, decision, reply):
        raise HTTPException(status_code=404, detail="Ticket not found.")

    return {
        "ticket_id": ticket_id,
        "review_status": decision,
        "message": "Review decision saved successfully."
    }


@router.get("/tickets")
async def list_tickets():
    return {"tickets": get_tickets()}


@router.get("/analytics")
async def ticket_analytics():
    return get_analytics()


@router.get("/metrics")
async def prometheus_metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@router.get("/health", response_model=HealthResponse, status_code=status.HTTP_200_OK)
async def health() -> HealthResponse:
    models_available = []
    if baseline_model:
        models_available.append("baseline")
    if transformer_model:
        models_available.append("transformer")
    if ensemble_model:
        models_available.append("ensemble")
    return HealthResponse(status="healthy", models_available=models_available)