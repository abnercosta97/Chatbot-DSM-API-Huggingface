import os
import shutil
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

MODEL = "google-t5/t5-small"  # ID correto!
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CONTEXT_PATH = "context.txt"
FAISS_INDEX_PATH = "faiss_index.bin"
CACHE_DIR = "./cache"

# Verifica espaço em disco
if os.path.exists(CACHE_DIR):
    print(f"Cache encontrado em {CACHE_DIR}. Limpando para evitar conflitos...")
    shutil.rmtree(CACHE_DIR)
os.makedirs(CACHE_DIR, exist_ok=True)

# Carrega tokenizer e modelo para criar cache
print("Baixando e salvando modelo...")
tokenizer = AutoTokenizer.from_pretrained(MODEL, cache_dir=CACHE_DIR)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, dtype=torch.float16, cache_dir=CACHE_DIR)
print(f"Modelo e tokenizer salvos em {CACHE_DIR}")

# Gera índice FAISS
def load_chunks(path, chunk_size=300, overlap=30):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start = end - overlap
    return [c for c in chunks if len(c) > 10]

print("Gerando índice FAISS...")
emb_model = SentenceTransformer(EMBED_MODEL, device="cpu", cache_folder=CACHE_DIR)
chunks = load_chunks(CONTEXT_PATH)
embeddings = emb_model.encode(chunks, convert_to_numpy=True, normalize_embeddings=True, batch_size=4)
dim = embeddings.shape[1]
index = faiss.IndexFlatIP(dim)
index.add(embeddings)
faiss.write_index(index, FAISS_INDEX_PATH)
with open("chunks.txt", "w", encoding="utf-8") as f:
    f.write("\n---\n".join(chunks))
print("Arquivos gerados: faiss_index.bin, chunks.txt, cache do modelo.")