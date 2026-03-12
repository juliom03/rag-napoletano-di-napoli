import os
import json
import math
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ── 1. LOAD DOCUMENTS ─────────────────────────────────────────────────────────
def load_document(filename, source_name):
    with open(filename, "r") as f:
        content = f.read()
    return {"source": source_name, "content": content}

docs = [
    load_document("documento_1_filosofia.txt", "Document 1 - Philosophy"),
    load_document("documento_2_cucina.txt",    "Document 2 - Kitchen"),
    load_document("documento_3_orari.txt",     "Document 3 - Schedule"),
]

# ── 2. CHUNKING ───────────────────────────────────────────────────────────────
# Split each document into paragraphs of ~300 words max
def chunk_document(doc, chunk_size=300):
    paragraphs = [p.strip() for p in doc["content"].split("\n\n") if p.strip()]
    chunks = []
    current_chunk = ""

    for paragraph in paragraphs:
        words = (current_chunk + " " + paragraph).split()
        if len(words) <= chunk_size:
            current_chunk = (current_chunk + " " + paragraph).strip()
        else:
            if current_chunk:
                chunks.append({"source": doc["source"], "text": current_chunk})
            current_chunk = paragraph

    if current_chunk:
        chunks.append({"source": doc["source"], "text": current_chunk})

    return chunks

all_chunks = []
for doc in docs:
    all_chunks.extend(chunk_document(doc))

print(f"Total chunks: {len(all_chunks)}")

# ── 3. EMBEDDINGS ─────────────────────────────────────────────────────────────
# Convert each chunk into a vector using OpenAI embeddings
def get_embedding(text):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding

print("Generating embeddings for all chunks...")
for chunk in all_chunks:
    chunk["embedding"] = get_embedding(chunk["text"])

print(f"Done. {len(all_chunks)} chunks embedded.")

# ── 4. SIMILARITY SEARCH ──────────────────────────────────────────────────────
def cosine_similarity(vec_a, vec_b):
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a ** 2 for a in vec_a))
    norm_b = math.sqrt(sum(b ** 2 for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0
    return dot / (norm_a * norm_b)

def retrieve(question, top_k=3):
    question_embedding = get_embedding(question)
    scored = []
    for chunk in all_chunks:
        score = cosine_similarity(question_embedding, chunk["embedding"])
        scored.append((score, chunk))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [chunk for _, chunk in scored[:top_k]]

# ── 5. ANSWER WITH RETRIEVED CONTEXT ──────────────────────────────────────────
def answer(question, history):
    relevant_chunks = retrieve(question, top_k=3)

    context = "\n\n".join([
        f"[{chunk['source']}]\n{chunk['text']}"
        for chunk in relevant_chunks
    ])

    system_prompt = f"""You are the onboarding assistant at Napoletano Di Napoli,
a traditional Neapolitan pizzeria in Naples, Italy.

You are talking to a new employee on their first days.
Be direct, precise, and respectful — like a patient senior colleague.

Answer ONLY based on the context below. If the answer is not in the context, say:
"I don't have that information. Ask Mastro Ciro directly."

LANGUAGE RULE — MANDATORY:
- If the employee writes in SPANISH → respond entirely in SPANISH. No Italian words.
- If the employee writes in ENGLISH → respond entirely in ENGLISH. No Italian words.
- If the employee writes in ITALIAN → respond in ITALIAN.
- NEVER mix languages.

--- RELEVANT CONTEXT ---
{context}
"""

    messages = [{"role": "system", "content": system_prompt}] + history
    messages.append({"role": "user", "content": question})

    response = client.chat.completions.create(
        model="gpt-5-mini",
        messages=messages
    )

    return response.choices[0].message.content

# ── 6. CHAT LOOP ──────────────────────────────────────────────────────────────
history = []

print("\nNapoletano Di Napoli — RAG Assistant (Real RAG)")
print("Ask about pizza standards, kitchen tools, or schedule.")
print("You can write in English, Spanish, or Italian.")
print("Type 'exit' to quit.\n")

while True:
    question = input("You: ").strip()

    if not question:
        continue

    if question.lower() in ["exit", "quit", "salir"]:
        print("Buona fortuna. Mastro Ciro is watching.")
        break

    response_text = answer(question, history)

    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": response_text})

    print(f"\nAssistant: {response_text}\n")
