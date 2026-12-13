from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from predict import predict


app = FastAPI(title="VietVerify ML", version="0.1.0")


class PredictionRequest(BaseModel):
    text: str = Field(min_length=20, max_length=500_000)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "vietverify-ml"}


@app.post("/predict")
def predict_text(request: PredictionRequest) -> dict:
    try:
        return predict(request.text)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
