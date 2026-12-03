import os
import json
import urllib.request
import numpy as np
import tensorflow as tf
import keras_hub
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(
    title="SupportFlow AI — Multi-Task Ticket Triage API",
    description="Simultaneously routes customer support tickets to departments and predicts urgency using a Two-Head DistilBERT Transformer.",
    version="1.0.0",
)

# 1. Load label mappings
with open("models/support_labels.json", "r") as f:
    LABELS = json.load(f)

DEPARTMENTS = LABELS["departments"]
PRIORITIES = LABELS["priorities"]

# 2. Download standard DistilBERT WordPiece vocab once (230 KB, no Kaggle login needed)
vocab_path = "models/vocab.txt"
if not os.path.exists(vocab_path):
    urllib.request.urlretrieve("https://huggingface.co", vocab_path)

tokenizer = keras_hub.models.DistilBertTokenizer(vocabulary=vocab_path)
preprocessor = keras_hub.models.DistilBertPreprocessor(
    tokenizer=tokenizer, sequence_length=160
)

# 3. Rebuild exact Two-Head DistilBERT architecture & load your trained weights
backbone = keras_hub.models.DistilBertBackbone(
    vocabulary_size=tokenizer.vocabulary_size(),
    num_layers=6,
    num_heads=12,
    hidden_dim=768,
    intermediate_dim=3072,
    max_sequence_length=512,
)

token_ids = tf.keras.Input(shape=(160,), dtype=tf.int32, name="token_ids")
padding_mask = tf.keras.Input(shape=(160,), dtype=tf.int32, name="padding_mask")

x = backbone({"token_ids": token_ids, "padding_mask": padding_mask})
cls_output = x[:, 0, :]
shared_dense = tf.keras.layers.Dropout(0.3)(cls_output)
shared_dense = tf.keras.layers.Dense(128, activation="relu")(shared_dense)

dept_head = tf.keras.layers.Dense(
    len(DEPARTMENTS), activation="softmax", name="department"
)(shared_dense)
prio_head = tf.keras.layers.Dense(
    len(PRIORITIES), activation="softmax", name="priority"
)(shared_dense)

model = tf.keras.Model(
    inputs={"token_ids": token_ids, "padding_mask": padding_mask},
    outputs={"department": dept_head, "priority": prio_head},
)

model.load_weights("models/supportflow.keras", skip_mismatch=True)

SLA_MINUTES = {"Critical": 15, "High": 60, "Medium": 240, "Low": 1440}


class TicketRequest(BaseModel):
    subject: str
    description: str
    product: str = "General Product"


@app.get("/")
def health_check():
    return {
        "status": "online",
        "architecture": "Two-Head DistilBERT Multi-Task Network",
        "departments": DEPARTMENTS,
        "priorities": PRIORITIES,
    }


@app.post("/triage")
def triage_ticket(ticket: TicketRequest):
    formatted_text = f"Subject: {ticket.subject}. Description: {ticket.description} (Product: {ticket.product})"
    tokenized = preprocessor(tf.constant([formatted_text]))

    outputs = model.predict(tokenized, verbose=0)

    dept_probs = outputs["department"][0]
    prio_probs = outputs["priority"][0]

    dept_idx = int(np.argmax(dept_probs))
    prio_idx = int(np.argmax(prio_probs))

    assigned_dept = DEPARTMENTS[dept_idx]
    assigned_prio = PRIORITIES[prio_idx]

    dept_conf = float(dept_probs[dept_idx])
    prio_conf = float(prio_probs[prio_idx])

    needs_review = dept_conf < 0.65 or prio_conf < 0.65

    return {
        "assigned_department": assigned_dept,
        "department_confidence_percent": round(dept_conf * 100, 2),
        "urgency_level": assigned_prio,
        "urgency_confidence_percent": round(prio_conf * 100, 2),
        "sla_response_target_minutes": SLA_MINUTES.get(assigned_prio, 240),
        "needs_human_review": needs_review,
    }
