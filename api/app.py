from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from api.model_loader import load_all_models
from api.predictor import predict_one
from api.schemas import PredictRequest, PredictResponse

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Strict assignment requirement: preload all six models once at startup.
    app.state.models = load_all_models()
    yield
    app.state.models.clear()

app = FastAPI(
    title="AG News Topic Classification API",
    description="Compare six fine-tuned Transformer models on AG News.",
    version="1.0.0",
    lifespan=lifespan,
)

@app.get("/")
def root():
    return {"message": "AG News classification API", "docs": "/docs"}

@app.get("/health")
def health(request: Request):
    loaded = getattr(request.app.state, "models", {})
    return {"status": "ok", "loaded_models": sorted(loaded.keys())}

@app.get("/models")
def list_models(request: Request):
    loaded = getattr(request.app.state, "models", {})
    return {"models": sorted(loaded.keys())}

@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request):
    model_name = payload.model.strip().lower()
    models = getattr(request.app.state, "models", {})
    if model_name not in models:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown or unavailable model. Choose one of: {sorted(models.keys())}"
        )
    try:
        return predict_one(payload.text, model_name, models)
    except Exception:
        raise HTTPException(status_code=500, detail="Prediction failed. Check server logs.")
