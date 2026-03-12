# 🍕 Napoletano Di Napoli — RAG Onboarding Assistant

A RAG-based onboarding assistant for a Neapolitan pizzeria.
Built to demonstrate two approaches to Retrieval-Augmented Generation.

## Project Structure

```
napoletano_di_napoli/
├── app.py                  # Streamlit app (two tabs: Simple RAG vs Real RAG)
├── src/
│   ├── rag_simple.py       # Context stuffing — full documents in system prompt
│   └── rag_real.py         # Real RAG — chunking + embeddings + cosine similarity
├── data/
│   ├── documento_1_filosofia.txt   # Pizza philosophy & standards (Italian)
│   ├── documento_2_cucina.txt      # Kitchen tools & operations (Italian)
│   └── documento_3_orari.txt       # Schedule & calendar (Italian)
├── requirements.txt
├── .env.example            # Template — copy to .env and add your API key
└── .gitignore
```

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/your-username/rag-napoletano-di-napoli.git
cd napoletano-di-napoli

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up your API key
cp .env.example .env
# Edit .env and add your OpenAI API key

# 5. Run the app
streamlit run app.py
```

## Two Approaches

| | Simple RAG | Real RAG |
|---|---|---|
| Method | Full documents in system prompt | Chunking + embeddings + cosine similarity |
| Tokens per request | ~2,000 | ~400 |
| Model | gpt-5-mini | gpt-5-mini |
| Cost | Higher | ~5x cheaper |

## Cross-language Demo

Documents are in Italian. Ask in English, Spanish, or Italian — the assistant responds in your language.
