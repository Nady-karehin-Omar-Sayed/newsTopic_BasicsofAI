import torch

def predict_one(text: str, model_name: str, model_store: dict) -> dict:
    if model_name not in model_store:
        raise KeyError(f"Unknown model '{model_name}'")
    bundle = model_store[model_name]
    tokenizer, model, device = bundle["tokenizer"], bundle["model"], bundle["device"]
    encoded = tokenizer(
        text, return_tensors="pt", truncation=True, padding=True, max_length=256
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.inference_mode():
        logits = model(**encoded).logits
        probs = torch.softmax(logits, dim=-1)[0].detach().cpu().tolist()

    id2label = model.config.id2label or {}
    labels = {}
    for i in range(len(probs)):
        label = id2label.get(i, id2label.get(str(i), f"LABEL_{i}"))
        # Normalize common fallback names if a checkpoint was saved without labels.
        labels[str(label)] = float(probs[i])
    best_label = max(labels, key=labels.get)
    return {
        "model": model_name,
        "predicted_category": best_label,
        "confidence": float(max(probs)),
        "probabilities": labels,
    }
