import json
import re
import chromadb

from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi


# ============================================================
# CONFIGURATION
# ============================================================

EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"

CHROMA_PATH = "data/chroma_db"
COLLECTION_NAME = "bns_sections"

CHUNKS_FILE = "data/processed/bns_chunks.json"

DENSE_TOP_K = 20
BM25_TOP_K = 20

FINAL_TOP_K = 15

# Standard RRF constant
RRF_K = 60


# ============================================================
# LOAD CHUNKS
# ============================================================

print("=" * 70)
print("LegalRAG - Hybrid Retrieval")
print("=" * 70)

print("\nLoading legal chunks...")

with open(
    CHUNKS_FILE,
    "r",
    encoding="utf-8"
) as file:
    chunks = json.load(file)

print(
    f"Total chunks loaded: {len(chunks)}"
)


# ============================================================
# BM25 TOKENIZER
# ============================================================

def tokenize(text):
    """
    Simple normalization for BM25.

    Converts text to lowercase and keeps
    meaningful alphanumeric tokens.
    """

    text = text.lower()

    tokens = re.findall(
        r"\b[a-z0-9]+\b",
        text
    )

    return tokens


# ============================================================
# BUILD BM25 INDEX
# ============================================================

print("\nBuilding BM25 index...")

bm25_documents = []

for chunk in chunks:

    text = (
        chunk["heading"]
        + " "
        + chunk["text"]
    )

    bm25_documents.append(
        tokenize(text)
    )


bm25 = BM25Okapi(
    bm25_documents
)

print("BM25 index ready.")


# ============================================================
# CREATE CHUNK LOOKUP
# ============================================================

chunk_lookup = {}

for chunk in chunks:

    chunk_lookup[
        chunk["chunk_id"]
    ] = chunk


# ============================================================
# LOAD EMBEDDING MODEL
# ============================================================

print(
    "\nLoading embedding model..."
)

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL
)

print(
    "Embedding model loaded."
)


# ============================================================
# CONNECT TO CHROMADB
# ============================================================

print(
    "\nConnecting to ChromaDB..."
)

client = chromadb.PersistentClient(
    path=CHROMA_PATH
)

collection = client.get_collection(
    name=COLLECTION_NAME
)

print(
    "ChromaDB connected."
)


# ============================================================
# RRF FUNCTION
# ============================================================

def reciprocal_rank_fusion(
    dense_results,
    bm25_results,
    k=RRF_K
):
    """
    Combine rankings using Reciprocal Rank Fusion.

    RRF score:

        1 / (k + rank)

    Rank starts at 1.
    """

    fused_scores = {}

    # --------------------------------------------------------
    # Dense ranking
    # --------------------------------------------------------

    for rank, chunk_id in enumerate(
        dense_results,
        start=1
    ):

        if chunk_id not in fused_scores:
            fused_scores[chunk_id] = {
                "rrf_score": 0.0,
                "dense_rank": None,
                "bm25_rank": None
            }

        fused_scores[
            chunk_id
        ]["rrf_score"] += (
            1 / (k + rank)
        )

        fused_scores[
            chunk_id
        ]["dense_rank"] = rank

    # --------------------------------------------------------
    # BM25 ranking
    # --------------------------------------------------------

    for rank, chunk_id in enumerate(
        bm25_results,
        start=1
    ):

        if chunk_id not in fused_scores:
            fused_scores[chunk_id] = {
                "rrf_score": 0.0,
                "dense_rank": None,
                "bm25_rank": None
            }

        fused_scores[
            chunk_id
        ]["rrf_score"] += (
            1 / (k + rank)
        )

        fused_scores[
            chunk_id
        ]["bm25_rank"] = rank

    # --------------------------------------------------------
    # Sort
    # --------------------------------------------------------

    ranked = sorted(

        fused_scores.items(),

        key=lambda x:
            x[1]["rrf_score"],

        reverse=True
    )

    return ranked


# ============================================================
# USER QUERY
# ============================================================

complaint = input(
    "\nEnter your complaint: "
)


# ============================================================
# 1. DENSE RETRIEVAL
# ============================================================

print(
    "\nRunning dense retrieval..."
)

query_embedding = embedding_model.encode_query(
    complaint,
    normalize_embeddings=True
)

dense_results = collection.query(

    query_embeddings=[
        query_embedding.tolist()
    ],

    n_results=DENSE_TOP_K,

    include=[
        "documents",
        "metadatas",
        "distances"
    ]
)


dense_ids = dense_results["ids"][0]

dense_distances = (
    dense_results["distances"][0]
)


# Create distance lookup

dense_distance_lookup = {}

for chunk_id, distance in zip(
    dense_ids,
    dense_distances
):

    dense_distance_lookup[
        chunk_id
    ] = distance


print(
    f"Dense results: {len(dense_ids)}"
)


# ============================================================
# 2. BM25 RETRIEVAL
# ============================================================

print(
    "Running BM25 retrieval..."
)

query_tokens = tokenize(
    complaint
)

bm25_scores = bm25.get_scores(
    query_tokens
)


# Get top BM25 results

bm25_top_indices = sorted(

    range(len(bm25_scores)),

    key=lambda i:
        bm25_scores[i],

    reverse=True

)[:BM25_TOP_K]


bm25_ids = []

bm25_score_lookup = {}

for index in bm25_top_indices:

    chunk_id = chunks[
        index
    ]["chunk_id"]

    bm25_ids.append(
        chunk_id
    )

    bm25_score_lookup[
        chunk_id
    ] = float(
        bm25_scores[index]
    )


print(
    f"BM25 results: {len(bm25_ids)}"
)


# ============================================================
# 3. HYBRID FUSION
# ============================================================

print(
    "\nCombining rankings using RRF..."
)

hybrid_results = reciprocal_rank_fusion(

    dense_results=dense_ids,

    bm25_results=bm25_ids
)


# ============================================================
# 4. DISPLAY RESULTS
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "HYBRID RETRIEVAL RESULTS"
)

print(
    "=" * 70
)


for final_rank, (
    chunk_id,
    fusion_data
) in enumerate(
    hybrid_results[:FINAL_TOP_K],
    start=1
):

    chunk = chunk_lookup[
        chunk_id
    ]

    print(
        "\n" + "-" * 70
    )

    print(
        f"Final Rank: {final_rank}"
    )

    print(
        f"Chunk ID: {chunk_id}"
    )

    print(
        f"Section: "
        f"{chunk['section_number']}"
    )

    print(
        f"Heading: "
        f"{chunk['heading']}"
    )

    print(
        f"Pages: "
        f"{chunk['page_start']}-"
        f"{chunk['page_end']}"
    )

    print(
        f"RRF Score: "
        f"{fusion_data['rrf_score']:.6f}"
    )

    print(
        f"Dense Rank: "
        f"{fusion_data['dense_rank']}"
    )

    print(
        f"BM25 Rank: "
        f"{fusion_data['bm25_rank']}"
    )

    if chunk_id in dense_distance_lookup:

        print(
            f"Dense Distance: "
            f"{dense_distance_lookup[chunk_id]:.6f}"
        )

    else:

        print(
            "Dense Distance: Not in top dense results"
        )

    if chunk_id in bm25_score_lookup:

        print(
            f"BM25 Score: "
            f"{bm25_score_lookup[chunk_id]:.6f}"
        )

    else:

        print(
            "BM25 Score: Not in top BM25 results"
        )

    print(
        "\nProvision:"
    )

    print(
        chunk["text"]
    )


print(
    "\n" + "=" * 70
)


'''                    Complaint
                       │
             ┌─────────┴─────────┐
             ↓                   ↓
        BGE Semantic          BM25
          Retrieval          Retrieval
             │                   │
          Top 20               Top 20
             │                   │
             └─────────┬─────────┘
                       ↓
                      RRF
                       ↓
                 Hybrid Top 15

    ---------IMPORTANT---------         
'''