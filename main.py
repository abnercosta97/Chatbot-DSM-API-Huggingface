import os, faiss, pickle, httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import json

# ==== CONFIG ====
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")
MODEL = os.getenv("HF_MODEL", "meta-llama/Llama-3.2-1B-Instruct")
EMBED_MODEL = "sentence-transformers/paraphrase-MiniLM-L6-v2"
INDEX_PATH = "dsm_index.faiss"
CHUNKS_PATH = "chunks.jsonl"
TOP_K = 4

if not HF_TOKEN:
    raise RuntimeError("Defina HF_TOKEN no .env ou variável de ambiente.")

# ==== LOAD INDEX AND CHUNKS ====
print("Carregando índice FAISS e chunks...")
index = faiss.read_index(INDEX_PATH)

chunks = []
with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
    for line in f:
        item = json.loads(line)
        chunks.append(item["text"])

emb_model = SentenceTransformer(EMBED_MODEL)
print(f"Chunks carregados: {len(chunks)}, vetores no índice: {index.ntotal}")

# ==== FASTAPI ====
app = FastAPI(title="Chatbot DSM Fatec com RAG")

class ChatRequest(BaseModel):
    question: str
    max_new_tokens: int = 200
    temperature: float = 0.2

def build_prompt(question: str, retrieved_chunks: list[str]) -> str:
    context_text = "\n\n".join(retrieved_chunks)
    return (
        "Você é um assistente que responde perguntas sobre o Curso de Desenvolvimento de Software Multiplataforma (DSM) "
        "da FATEC. Use apenas as informações abaixo para responder. Se não tiver certeza, diga que não sabe.\n\n"
        f"CONTEXT:\n{context_text}\n\n"
        f"PERGUNTA:\n{question}\n\n"
        "RESPOSTA (em português, objetiva e clara):"
    )

def retrieve_context(question: str, top_k: int = TOP_K):
    q_emb = emb_model.encode([question], convert_to_numpy=True, normalize_embeddings=True)
    scores, idxs = index.search(q_emb, top_k)
    return [chunks[i] for i in idxs[0]]

async def call_hf(prompt: str, max_new_tokens: int, temperature: float) -> str:
    """Faz a chamada ao endpoint padronizado de chat completions da Hugging Face."""
    API_URL = "https://router.huggingface.co/v1/chat/completions"
    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "Você é um assistente útil em português."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_new_tokens,
        "temperature": temperature,
    }
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(API_URL, headers=headers, json=payload)
        if resp.status_code != 200:
            raise HTTPException(500, f"HuggingFace API error: {resp.text}")
        data = resp.json()
        try:
            return data["choices"][0]["message"]["content"]
        except Exception:
            return str(data)


@app.get("/")
def root():
    return {"status": "ok", "chunks": len(chunks), "vectors": index.ntotal}

@app.post("/chat")
async def chat(req: ChatRequest):
    relevant_chunks = retrieve_context(req.question)
    prompt = build_prompt(req.question, relevant_chunks)
    answer = await call_hf(prompt, req.max_new_tokens, req.temperature)
    return {"question": req.question, "answer": answer.strip()}
