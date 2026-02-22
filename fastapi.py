import os
os.environ["TRANSFORMERS_NO_TF"] = "1"

import torch
import torch.nn as nn
import pytorch_lightning as pl
from transformers import AutoModel, AutoTokenizer
from fastapi import FastAPI
from pydantic import BaseModel
import pickle

# =======================
# CONFIG
# =======================
CKPT_PATH = "DistilBERT-epochepoch=01-valloss=val_loss=2.96.ckpt"
ENCODERS_PATH = "encoders.pkl"
DEVICE = "cpu"
MAX_LENGTH = 128

N_CLASSES = {
    "supergroup": 32,
    "group": 228,
    "module": 449,
    "brand": 4140
}

SPECIAL_SUPERGROUPS = [
    "clothing & personal accessories",
    "garden flora",
    "home do it yourself",
    "home furnishings & decor",
    "toys",
    "stationary and printed materials",
    "homecare merchandise",
    "print and pet care",
    "automotive",
    "cooking appliances",
    "home entertaiment",
    "sports and leisure",
     "photo"
]

# =======================
# MODELO
# =======================
class MultiOutputDistilBERT(pl.LightningModule):
    def __init__(self, num_classes_dict):
        super().__init__()
        self.bert = AutoModel.from_pretrained("distilbert-base-uncased")
        hidden_size = self.bert.config.hidden_size
        self.classifier_supergroup = nn.Linear(hidden_size, num_classes_dict["supergroup"])
        self.classifier_group = nn.Linear(hidden_size, num_classes_dict["group"])
        self.classifier_module = nn.Linear(hidden_size, num_classes_dict["module"])
        self.classifier_brand = nn.Linear(hidden_size, num_classes_dict["brand"])

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_embedding = outputs.last_hidden_state[:, 0]
        return {
            "supergroup": self.classifier_supergroup(cls_embedding),
            "group": self.classifier_group(cls_embedding),
            "module": self.classifier_module(cls_embedding),
            "brand": self.classifier_brand(cls_embedding),
        }

# =======================
# CARGAR CHECKPOINT
# =======================
checkpoint = torch.load(
    CKPT_PATH,
    map_location=DEVICE,
    weights_only=True
)

state_dict = checkpoint["state_dict"]
state_dict.pop("classifier_brand.weight", None)
state_dict.pop("classifier_brand.bias", None)

model = MultiOutputDistilBERT(N_CLASSES)
model.load_state_dict(state_dict, strict=False)
model.eval().to(DEVICE)

# =======================
# TOKENIZER
# =======================
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

# =======================
# CARGAR ENCODERS
# =======================
with open(ENCODERS_PATH, "rb") as f:
    encoders = pickle.load(f)

# =======================
# FASTAPI
# =======================
app = FastAPI(title="DistilBERT Multi-Output API")

class Item(BaseModel):
    description: str
    retailer: str

@app.post("/predict")
def predict(item: Item):
    text = f"{item.description} {item.retailer}"

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    predictions = {}
    for cat, logits in outputs.items():
        idx = torch.argmax(logits, dim=1).item()
        predictions[cat] = encoders[cat].inverse_transform([idx])[0]

    if predictions["supergroup"].lower() in [sg.lower() for sg in SPECIAL_SUPERGROUPS]:
        predictions["brand"] = "receipt all"

    return predictions
