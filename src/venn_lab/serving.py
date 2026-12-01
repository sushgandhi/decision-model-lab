import threading

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .training import Predictor


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    texts: list[str] = Field(min_length=1, max_length=32)


def create_app(model, *, device="auto", offline=True, predictor=None):
    predictor = predictor or Predictor(model, device=device, offline=offline)
    lock = threading.Lock()
    app = FastAPI(title="Venn Lab", docs_url="/docs")

    @app.get("/health")
    def health():
        return {"status": "ready", "form": predictor.metadata["form"]}

    @app.post("/predict")
    def predict(request: PredictionRequest):
        try:
            with lock:
                return predictor.predict(request.texts)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    return app
