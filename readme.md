# 🕵️‍♂️ LLM Fact Checker — Mini RAG AI Agent

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

A simple, clean, single-file README for your **LLM-Powered Fact Checker** — a Streamlit app that takes any social-media post or news statement, extracts claims, retrieves evidence from an embedded factbase, compares it using an LLM (OpenAI), and outputs a structured verdict (`True`, `False`, `Unverifiable`) with reasoning + evidence.

---

## ⭐ Features

- Upload a CSV/TXT file of trusted facts (or use built-in demo factbase)
- Sentence-Transformer embeddings (`MiniLM-L6-v2`)
- FAISS vector search for top-k evidence retrieval
- Claim extraction using spaCy
- LLM (OpenAI) comparison and JSON verdict generation
- View + download final `factcheck_result.json`
- Streamlit-based interactive UI

---

## 📥 Quick Install & Run (copy-paste)

```bash
# 1) Clone repo
git clone https://github.com/ShivangRustagi04/Artikate
cd Artikate

# 2) Create & activate venv
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows (PowerShell)
.venv\Scripts\activate

# 3) Install dependencies
pip install -r requirements.txt

# 4) Create .env
# (create file named .env in project root containing:)
echo "OPENAI_API_KEY=sk-..." > .env

# 5) Run the Streamlit Fact Checker
streamlit run main.py
```

## File Structure
  ```bash 
├─ main.py                    # Streamlit Fact Checker App (RAG system)
├─ requirements.txt           # All dependencies
├─ facts.csv           # Sample factbase (demo)
├─ samples/                   # Example input/output JSONs
├─ README.md                  # Documentation
└─ .env                       # OpenAI API Key (not tracked)
```

## Usage
Using a combination of NLP, embeddings, and LLM reasoning, the app:

# 1️⃣ Claim Extraction

Extracts important candidate claims using spaCy (entities, noun phrases, full input, etc.).

# 2️⃣ Embedding + Vector Search

Embeds factbase using Sentence Transformers

Builds FAISS index

Retrieves top-k most similar evidence

# 3️⃣ LLM Comparison

LLM evaluates:

Does evidence support the claim?

Does evidence contradict the claim?

Is evidence insufficient / ambiguous?

# 4️⃣ Download Final Fact-Check JSON

The app allows exporting the output.
