#  AG News project files

## Included
- `notebooks/00_data_exploration_baseline.ipynb`: data loading, EDA, shared split, TF-IDF + Logistic Regression baseline.
- `notebooks/01_deberta.ipynb`: DeBERTa-v3-small fine-tuning and final evaluation.
- `notebooks/data/README.md`: dataset and shared split instructions.
- `api/`: FastAPI service that preloads all six models once at startup.
- `frontend/streamlit_app.py`: Streamlit interface with single-model and model-comparison views.
- `requirements.txt`: Python dependencies for the notebooks, API and frontend.

## Setup
Create and activate a Python environment, then install:

```bash
pip install -r requirements.txt
```

With the project's conda environment:

```bash
conda activate ml
pip install -r requirements.txt
```

Run notebooks from the repository root so relative paths resolve correctly. Run the data notebook first, then the DeBERTa notebook.

## Model artifact folders required by the API
After all six members finish training, put their fine-tuned Hugging Face model directories here:

```text
models/distilbert/
models/bert/
models/roberta/
models/albert/
models/electra/
models/deberta/
```

The loader checks `models/<name>` first and falls back to `notebooks/models/<name>`, so a model trained from inside the `notebooks` directory can stay there.

Each folder must contain `config.json`, model weights, tokenizer files, and a valid four-class `id2label` mapping. By default the API fails at startup if a model folder is missing, because the assignment requires all selected models to be loaded once at startup. For local development with only some models present, set `AGNEWS_ALLOW_PARTIAL=1`.

## Start the API
From the project root:

```bash
# CPU (recommended on a 4 GB GPU, since six fp32 models may not fit)
CUDA_VISIBLE_DEVICES="" uvicorn api.app:app --host 0.0.0.0 --port 8000
```

```bash
# GPU
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

```bash
# Development: start with whatever model folders exist
AGNEWS_ALLOW_PARTIAL=1 CUDA_VISIBLE_DEVICES="" uvicorn api.app:app --port 8000
```

Environment variables:

| Variable | Effect |
|---|---|
| `AGNEWS_ALLOW_PARTIAL=1` | Start even when some model folders are missing (development only). |
| `AGNEWS_DEVICE=cpu` or `cuda` | Force the inference device instead of auto-detecting. |
| `CUDA_VISIBLE_DEVICES=""` | Hide the GPU from PyTorch, forcing CPU inference. |

Open `http://127.0.0.1:8000/docs` for interactive API documentation.

## Start the frontend
In a second terminal, from the project root:

```bash
streamlit run frontend/streamlit_app.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`). In the sidebar, choose **Single model** or **Compare models**. The comparison view runs the same text through every selected model and shows:

- a table of predicted category, confidence and client-side latency,
- how many models agree on the top category,
- grouped class-probability bars per model,
- raw probabilities in an expander.

## Test the API
With the API running:

```bash
# Liveness
curl http://127.0.0.1:8000/

# Health and the loaded model list
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/models

# Single prediction
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Manchester United beat Chelsea 2-0 in the Premier League", "model": "deberta"}'
```

Compare several models from the shell:

```bash
for m in deberta distilbert bert roberta albert electra; do
  curl -s -X POST http://127.0.0.1:8000/predict \
    -H "Content-Type: application/json" \
    -d "{\"text\": \"NASA launches a new Mars rover\", \"model\": \"$m\"}"
  echo
done
```

Expected response shape:

```json
{
  "model": "deberta",
  "predicted_category": "Sports",
  "confidence": 0.98,
  "probabilities": {"World": 0.01, "Sports": 0.98, "Business": 0.005, "Sci/Tech": 0.005}
}
```

## Important
The API preloads all six Transformer models into memory. This may exceed the RAM/VRAM available on a small machine; six fp32 models are roughly 2.5–3 GB of RAM plus PyTorch overhead. On a 4 GB GPU, run the API on CPU (`CUDA_VISIBLE_DEVICES=""`) or on a machine with sufficient memory. If that is not possible, discuss an approved alternative with your instructor; lazy loading would not strictly meet the stated startup-loading requirement.

The notebooks are runnable templates and do not contain fabricated execution outputs. Run every cell in your environment and save the notebooks with their real outputs before submission.
