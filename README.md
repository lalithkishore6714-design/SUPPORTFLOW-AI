🎫 SupportFlow AI — Multi-Task Customer Ticket Triage & Urgency Router

An end-to-end NLP microservice powered by a Two-Head DistilBERT Transformer that reads incoming customer support tickets and simultaneously predicts:
1. Target Department Routing (Billing inquiry, Cancellation request, Product inquiry, Refund request, Technical issue)
2. Urgency / Priority Level (Critical, High, Medium, Low) with automated SLA response timers and confidence-based human escalation.

🏗️ Architecture & Engineering Highlights

• Multi-Task Deep Learning (Y-Shaped Functional API): Fine-tuned a pre-trained DistilBERT Transformer backbone (6 layers, 768 hidden dim) branching into two parallel Dense softmax classification heads trained jointly on shared contextual [CLS] representations.
• Offline WordPiece Tokenization: Extracts and loads the 30,522-token WordPiece vocabulary locally (vocab.txt) for deterministic, offline inference without external hub dependencies during serving.
• Production Reliability Safeguards: Automatically flags ambiguous or low-confidence tickets ("needs_human_review": true) whenever either classification head's confidence falls below 65%, alongside dynamic SLA response targets (15m to 1440m).
• REST Inference API: Served via FastAPI with strict Pydantic request/response schema validation and interactive Swagger UI (/docs).

📂 Project Structure

Show Code
Download diagram SVG

🚀 Quickstart


1. Clone & Install Dependencies

bash
git clone https://github.com/lalithkishore6714-design/SUPPORTFLOW-AI.git
cd SUPPORTFLOW-AI
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
Use code with caution.

2. Add Trained Weights & Start the Server

Place your trained supportflow.keras model weights inside the models/ directory, then start Uvicorn:
bash
python -m uvicorn app.main:app
Use code with caution.

3. Test via Interactive Swagger UI

Open http://127.0.0.1:8000/docs in your browser and send a POST request to /triage.

📡 Sample API Request & Response


Request (POST /triage)

json
{
  "subject": "App crashes on payment screen",
  "description": "Every time I click Pay Now my app freezes and closes immediately.",
  "product": "Pro Plan"
}
Use code with caution.

Response (200 OK)

json
{
  "assigned_department": "Technical issue",
  "department_confidence_percent": 21.51,
  "urgency_level": "Critical",
  "urgency_confidence_percent": 26.91,
  "sla_response_target_minutes": 15,
  "needs_human_review": true
}
Use code with caution.

🛠️ Tech Stack

Python · TensorFlow · Keras · KerasHub · DistilBERT · FastAPI · Pydantic · Uvicorn · NumPy
