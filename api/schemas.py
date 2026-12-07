from pydantic import BaseModel, Field, ConfigDict

class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=5, max_length=10000)
    model: str = Field(default="deberta", min_length=1, max_length=32)

class PredictResponse(BaseModel):
    model: str
    predicted_category: str
    confidence: float
    probabilities: dict[str, float]
