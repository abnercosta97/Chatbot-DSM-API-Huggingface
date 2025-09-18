import os, faiss
from sentence_transformers import SentenceTransformer

# Limitar uso de CPU
os.environ["OMP_NUM_THREADS"] = "1"

CONTEXT_PATH = "context.txt"
INDEX_PATH = "dsm_index.faiss"
EMBED_MODEL = "sentence-transformers/paraphrase-MiniLM-L6-v2"
CHUNK_SIZE = 300
OVERLAP = 30
BATCH_SIZE = 8    # bem pequeno para evitar picos de RAM
CHECKPOINT_INTERVAL = 500  # salva a cada X chunks processados

def chunk_generator(file_path, chunk_size=300, overlap=30):
    """Lê o arquivo gradualmente e gera chunks."""
    buffer = ""
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            buffer += line.strip() + " "
            while len(buffer) >= chunk_size:
                yield buffer[:chunk_size].strip()
                buffer = buffer[chunk_size - overlap:]
    if buffer:
        yield buffer.strip()

print("Carregando modelo...")
model = SentenceTransformer(EMBED_MODEL)
dim = model.get_sentence_embedding_dimension()
index = faiss.IndexFlatIP(dim)

all_chunks = []
processed = 0

for chunk in chunk_generator(CONTEXT_PATH, CHUNK_SIZE, OVERLAP):
    all_chunks.append(chunk)
    if len(all_chunks) >= BATCH_SIZE:
        embeddings = model.encode(all_chunks, convert_to_numpy=True, normalize_embeddings=True)
        index.add(embeddings)
        processed += len(all_chunks)
        all_chunks = []
        # Checkpoint
        if processed % CHECKPOINT_INTERVAL == 0:
            faiss.write_index(index, INDEX_PATH)
            print(f"Checkpoint: {processed} chunks salvos.")
# processa o restante
if all_chunks:
    embeddings = model.encode(all_chunks, convert_to_numpy=True, normalize_embeddings=True)
    index.add(embeddings)

faiss.write_index(index, INDEX_PATH)
print(f"Finalizado. Total de chunks indexados: {processed + len(all_chunks)}")
