import os, faiss, json
from sentence_transformers import SentenceTransformer

# Limita o uso de CPU para evitar sobrecarga
os.environ["OMP_NUM_THREADS"] = "1"

CONTEXT_PATH = "context.txt"
INDEX_PATH = "dsm_index.faiss"
CHUNKS_PATH = "chunks.jsonl"   # Arquivo para salvar chunks
EMBED_MODEL = "sentence-transformers/paraphrase-MiniLM-L6-v2"

CHUNK_SIZE = 300
OVERLAP = 30
BATCH_SIZE = 8                # Pequeno para evitar picos de RAM
CHECKPOINT_INTERVAL = 500     # Salva a cada X chunks

def chunk_generator(file_path, chunk_size=300, overlap=30):
    """Lê o arquivo gradualmente e gera chunks de texto."""
    buffer = ""
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            buffer += line.strip() + " "
            while len(buffer) >= chunk_size:
                yield buffer[:chunk_size].strip()
                buffer = buffer[chunk_size - overlap:]
    if buffer:
        yield buffer.strip()

print("Carregando modelo de embeddings...")
model = SentenceTransformer(EMBED_MODEL)
dim = model.get_sentence_embedding_dimension()
index = faiss.IndexFlatIP(dim)

# Se já existe um índice salvo, carregue-o para continuar
if os.path.exists(INDEX_PATH):
    index = faiss.read_index(INDEX_PATH)
    print(f"Continuando a indexação em {INDEX_PATH}...")

processed = 0
batch = []

# Abre o arquivo de chunks para adicionar gradualmente
with open(CHUNKS_PATH, "a", encoding="utf-8") as chunks_file:
    for chunk in chunk_generator(CONTEXT_PATH, CHUNK_SIZE, OVERLAP):
        batch.append(chunk)
        # Salva o chunk no arquivo JSONL imediatamente para evitar perda de dados
        chunks_file.write(json.dumps({"id": processed + len(batch), "text": chunk}) + "\n")

        if len(batch) >= BATCH_SIZE:
            embeddings = model.encode(batch, convert_to_numpy=True, normalize_embeddings=True)
            index.add(embeddings)
            processed += len(batch)
            batch = []

            # Checkpoint periódico
            if processed % CHECKPOINT_INTERVAL == 0:
                faiss.write_index(index, INDEX_PATH)
                print(f"Checkpoint: {processed} chunks salvos.")

# Processa o restante que não atingiu o batch
if batch:
    embeddings = model.encode(batch, convert_to_numpy=True, normalize_embeddings=True)
    index.add(embeddings)
    processed += len(batch)

# Salva o índice final
faiss.write_index(index, INDEX_PATH)
print(f"Finalizado. Total de chunks indexados: {processed}")
print(f"Chunks salvos em {CHUNKS_PATH}")
