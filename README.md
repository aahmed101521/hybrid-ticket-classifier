#  Hybrid AI IT Support Ticket Classifier

A professional-grade, multi-model text classification pipeline built to automatically route IT and Customer Support tickets to the correct department. 

##  The Hybrid Architecture (The Traffic Cop)
To optimize for speed, compute cost, and accuracy, this system routes tickets through a 3-lane AI pipeline:

1. **The Fast Lane (Regex):** Lightning-fast rule matching for obvious, high-volume intents (e.g., "speak to human").
2. **The Smart Lane (BERT):** A `LogisticRegression` machine learning model trained on a localized `sentence-transformers` (all-MiniLM-L6-v2) embedding layer.
3. **The Fallback Lane (Local LLM):** A local `llama3.2` instance (via Ollama) acts as a safety net to reason about confusing, low-confidence tickets without hallucinating.

## Features
* **Batch Processing:** Ability to ingest massive CSV files of historical tickets and classify them asynchronously.
* **Live Web API:** Built with **FastAPI**, allowing frontend interfaces or chat systems to send single tickets and receive real-time JSON intent predictions.
* **100% Local:** No external API keys required; data never leaves the machine.

## 🛠️ How to Run
1. Install dependencies: `pip install -r requirements.txt`
2. Ensure you have the `ollama` application running on your machine with `llama3.2` pulled.
3. Start the Web API: `uvicorn server:app --reload`
4. Visit `http://127.0.0.1:8000/docs` to test the live endpoints.