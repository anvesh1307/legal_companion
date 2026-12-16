import json
import chromadb
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "data/processed/bns_chunks.json"
CHROMA_PATH = "data/chroma_db"
COLLECTION_NAME = "bns_sections"
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
BATCH_SIZE = 64


# ============================================================
# LOAD CHUNKS
# ============================================================


print("\nLoading legal chunks...")

with open(INPUT_FILE,"r",encoding="utf-8") as file:

    chunks = json.load(file)

print(
    f"Total chunks loaded: {len(chunks)}"
)


# ============================================================
# LOAD EMBEDDING MODEL
# ============================================================

print("\nLoading embedding model...")

print(f"Model: {EMBEDDING_MODEL}")

model = SentenceTransformer(EMBEDDING_MODEL)

print("Embedding model loaded successfully.")


# ============================================================
# CHROMA
# ============================================================

print(
    "\nConnecting to ChromaDB..."
)

client = chromadb.PersistentClient(
    path=CHROMA_PATH
)


# ============================================================
# RESET OLD COLLECTION
# ============================================================

# IMPORTANT:
# Your old collection was created using your previous
# embedding model.
#
# We are now rebuilding the index using BGE-base.
# Therefore, delete and recreate the collection.

try:

    client.delete_collection(name=COLLECTION_NAME)

    print(f"Deleted old collection: "f"{COLLECTION_NAME}")

except Exception:

    print("Old collection not found.")


collection = client.create_collection(

    name=COLLECTION_NAME,

    configuration={
        "hnsw": {
            "space": "cosine"
        }
    }
)

print(
    "New ChromaDB collection created."
)


# ============================================================
# PREPARE DATA
# ============================================================

documents = []
metadatas = []
ids = []


for chunk in chunks:

    documents.append(
        chunk["content"]
    )

    metadatas.append({

        "section_number":
            chunk["section_number"],

        "heading":
            chunk["heading"],

        "chunk_index":
            chunk["chunk_index"],

        "page_start":
            chunk["page_start"],

        "page_end":
            chunk["page_end"],

        "act":
            chunk["act"],

        "embedding_model":
            EMBEDDING_MODEL,
    })

    ids.append(
        chunk["chunk_id"]
    )


# ============================================================
# GENERATE EMBEDDINGS
# ============================================================

print(
    "\nGenerating embeddings..."
)

embeddings = model.encode(
    documents,
    prompt_name="document",
    batch_size=BATCH_SIZE,
    normalize_embeddings=True,
    show_progress_bar=True,
    convert_to_numpy=True
)

print(
    "\nEmbeddings generated successfully."
)


# ============================================================
# STORE IN CHROMA
# ============================================================

print(
    "\nAdding chunks to ChromaDB..."
)

for start in range(
    0,
    len(documents),
    BATCH_SIZE
):

    end = min(
        start + BATCH_SIZE,
        len(documents)
    )

    collection.add(

        ids=ids[start:end],

        documents=documents[start:end],

        metadatas=metadatas[start:end],

        embeddings=embeddings[start:end].tolist()
    )

    print(
        f"Added {end}/{len(documents)}"
    )


# ============================================================
# FINAL
# ============================================================

print("\n" + "=" * 70)

print(
    "VECTOR DATABASE CREATED SUCCESSFULLY"
)

print(
    f"Documents: {collection.count()}"
)

print(
    f"Model: {EMBEDDING_MODEL}"
)

print(
    f"Database: {CHROMA_PATH}"
)

print("=" * 70)