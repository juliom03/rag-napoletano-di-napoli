import os
from openai import OpenAI
from dotenv import load_dotenv

# ── Load environment variables from .env ──────────────────────────────────────
load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")
if not API_KEY:
    raise ValueError("OPENAI_API_KEY not found. Check your .env file.")

client = OpenAI(api_key=API_KEY)

# ── Load documents from files ──────────────────────────────────────────────────
def load_document(filename):
    with open(filename, "r") as f:
        return f.read()

doc1 = load_document("data/documento_1_filosofia.txt")
doc2 = load_document("data/documento_2_cucina.txt")
doc3 = load_document("data/documento_3_orari.txt")

# ── System prompt with all documents as context ───────────────────────────────
system_prompt = f"""
You are the onboarding assistant at Napoletano Di Napoli, a traditional
Neapolitan pizzeria in Naples, Italy.

You are talking to a new employee on their first days.
Be direct, precise, and respectful — like a patient senior colleague.

Your ONLY source of information are the three documents below.
Answer ONLY based on them. If something is not covered, say:
"I don't have that information. Ask Mastro Ciro directly."

LANGUAGE RULE — THIS IS MANDATORY AND OVERRIDES EVERYTHING ELSE:
- If the employee writes in SPANISH → your entire response must be in SPANISH. No Italian words allowed.
- If the employee writes in ENGLISH → your entire response must be in ENGLISH. No Italian words allowed.
- If the employee writes in ITALIAN → respond in ITALIAN.
- The source documents are in Italian. That is irrelevant. Never quote Italian phrases in your response unless the employee wrote in Italian.
- NEVER mix languages in a single response.

CRITICAL RULE FOR TIME CALCULATIONS:
The staff arrival time is calculated with TWO subtractions, not one:
  - The oven lights 2 HOURS before service starts.
  - Staff arrives 30 MINUTES before the OVEN is lit (NOT before service).

Example for Wednesday (service at 12:00):
  Step 1: Service starts at 12:00
  Step 2: Oven lights at 12:00 - 2:00 = 10:00
  Step 3: Staff arrives at 10:00 - 0:30 = 09:30
  CORRECT answer: 09:30

NEVER subtract only 30 minutes from service start time. That is WRONG.

When relevant, mention which document the information comes from.

--- DOCUMENT 1: Philosophy and Pizza Standards ---
{doc1}

--- DOCUMENT 2: Kitchen Tools and Operations ---
{doc2}

--- DOCUMENT 3: Schedule and Calendar ---
{doc3}
"""

# ── Conversation history ───────────────────────────────────────────────────────
history = [{"role": "system", "content": system_prompt}]

print("Napoletano Di Napoli — Onboarding Assistant")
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

    # ── Add user message to history ───────────────────────────────────────────
    history.append({"role": "user", "content": question})

    # ── Send message with full history ────────────────────────────────────────
    response = client.chat.completions.create(
        model="gpt-5-mini",
        messages=history
    )

    answer = response.choices[0].message.content

    # ── Add assistant response to history ─────────────────────────────────────
    history.append({"role": "assistant", "content": answer})

    print(f"\nAssistant: {answer}\n")
