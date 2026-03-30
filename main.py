from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

app = FastAPI()

model_name = "wonrax/phobert-base-vietnamese-sentiment"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

classifier = pipeline(
    "text-classification",
    model=model,
    tokenizer=tokenizer
)

class Request(BaseModel):
    text: str

@app.get("/")
def root():
    return {"message": "PhoBERT Sentiment API is running"}

@app.post("/predict")
def predict(req: Request):
    result = classifier(req.text)[0]
    return {
        "label": result["label"],
        "score": float(result["score"])
    }