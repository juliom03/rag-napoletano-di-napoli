import os
import math
import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ── Load documents ─────────────────────────────────────────────────────────────
def load_document(filename):
    with open(filename, "r") as f:
        return f.read()

doc1 = load_document("data/documento_1_filosofia.txt")
doc2 = load_document("data/documento_2_cucina.txt")
doc3 = load_document("data/documento_3_orari.txt")

LANGUAGE_RULE = """
LANGUAGE RULE — THIS IS MANDATORY AND OVERRIDES EVERYTHING ELSE:
- If the employee writes in SPANISH → your entire response must be in SPANISH. No Italian words allowed.
- If the employee writes in ENGLISH → your entire response must be in ENGLISH. No Italian words allowed.
- If the employee writes in ITALIAN → respond in ITALIAN.
- The source documents are in Italian. That is irrelevant. Never quote Italian phrases unless the employee wrote in Italian.
- NEVER mix languages in a single response.
"""

simple_system_prompt = f"""
You are the onboarding assistant at Napoletano Di Napoli, a traditional
Neapolitan pizzeria in Naples, Italy.

You are talking to a new employee on their first days.
Be direct, precise, and respectful — like a patient senior colleague.

Your ONLY source of information are the three documents below.
Answer ONLY based on them. If something is not covered, say:
"I don't have that information. Ask Mastro Ciro directly."

{LANGUAGE_RULE}

--- DOCUMENT 1: Philosophy and Pizza Standards ---
{doc1}

--- DOCUMENT 2: Kitchen Tools and Operations ---
{doc2}

--- DOCUMENT 3: Schedule and Calendar ---
{doc3}
"""

# ── Real RAG helpers ───────────────────────────────────────────────────────────
def chunk_document(source_name, content, chunk_size=300):
    paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
    chunks = []
    current_chunk = ""
    for paragraph in paragraphs:
        words = (current_chunk + " " + paragraph).split()
        if len(words) <= chunk_size:
            current_chunk = (current_chunk + " " + paragraph).strip()
        else:
            if current_chunk:
                chunks.append({"source": source_name, "text": current_chunk})
            current_chunk = paragraph
    if current_chunk:
        chunks.append({"source": source_name, "text": current_chunk})
    return chunks

def get_embedding(text):
    response = client.embeddings.create(model="text-embedding-3-small", input=text)
    return response.data[0].embedding

def cosine_similarity(vec_a, vec_b):
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a ** 2 for a in vec_a))
    norm_b = math.sqrt(sum(b ** 2 for b in vec_b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0

def retrieve(question, chunks, top_k=3):
    q_emb = get_embedding(question)
    scored = [(cosine_similarity(q_emb, c["embedding"]), c) for c in chunks]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:top_k]]

@st.cache_resource(show_spinner="Building embeddings...")
def build_chunks():
    all_chunks = []
    all_chunks.extend(chunk_document("Document 1 - Philosophy", doc1))
    all_chunks.extend(chunk_document("Document 2 - Kitchen",    doc2))
    all_chunks.extend(chunk_document("Document 3 - Schedule",   doc3))
    for chunk in all_chunks:
        chunk["embedding"] = get_embedding(chunk["text"])
    return all_chunks

# ── UI ─────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Napoletano Di Napoli", page_icon="🍕")
st.title("🍕 Napoletano Di Napoli")
st.caption("Onboarding assistant. Ask in English, Spanish, or Italian.")

tab1, tab2 = st.tabs(["🗂️ Simple RAG", "🔍 Real RAG"])

# ── Tab 1: Simple RAG ──────────────────────────────────────────────────────────
with tab1:
    st.markdown("**Context stuffing** — all 3 documents sent on every request.")

    if "simple_messages" not in st.session_state:
        st.session_state.simple_messages = [
            {"role": "system", "content": simple_system_prompt}
        ]

    for msg in st.session_state.simple_messages:
        if msg["role"] == "system":
            continue
        st.chat_message(msg["role"]).write(msg["content"])

    if question := st.chat_input("Ask something...", key="simple_input"):
        st.session_state.simple_messages.append({"role": "user", "content": question})
        st.chat_message("user").write(question)

        response = client.chat.completions.create(
            model="gpt-5-mini",
            messages=st.session_state.simple_messages
        )
        answer = response.choices[0].message.content
        st.session_state.simple_messages.append({"role": "assistant", "content": answer})
        st.chat_message("assistant").write(answer)

# ── Tab 2: Real RAG ────────────────────────────────────────────────────────────
with tab2:
    st.markdown("**Real RAG** — chunks + embeddings + cosine similarity. Only relevant fragments sent to the model.")

    chunks = build_chunks()

    if "real_messages" not in st.session_state:
        st.session_state.real_messages = []

    for msg in st.session_state.real_messages:
        st.chat_message(msg["role"]).write(msg["content"])

    if question := st.chat_input("Ask something...", key="real_input"):
        st.session_state.real_messages.append({"role": "user", "content": question})
        st.chat_message("user").write(question)

        relevant_chunks = retrieve(question, chunks, top_k=3)
        context = "\n\n".join([f"[{c['source']}]\n{c['text']}" for c in relevant_chunks])

        real_system_prompt = f"""You are the onboarding assistant at Napoletano Di Napoli,
a traditional Neapolitan pizzeria in Naples, Italy.

You are talking to a new employee on their first days.
Be direct, precise, and respectful — like a patient senior colleague.

Answer ONLY based on the context below. If the answer is not in the context, say:
"I don't have that information. Ask Mastro Ciro directly."

{LANGUAGE_RULE}

--- RELEVANT CONTEXT ---
{context}
"""
        messages = (
            [{"role": "system", "content": real_system_prompt}]
            + st.session_state.real_messages
        )

        response = client.chat.completions.create(
            model="gpt-5-mini",
            messages=messages
        )
        answer = response.choices[0].message.content
        st.session_state.real_messages.append({"role": "assistant", "content": answer})
        st.chat_message("assistant").write(answer)

        with st.expander("🔍 Retrieved chunks"):
            for c in relevant_chunks:
                st.markdown(f"**{c['source']}**")
                st.text(c["text"][:300] + "...")
