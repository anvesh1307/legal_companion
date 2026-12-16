import sys

# Fix Windows console encoding for Unicode output
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(
        encoding="utf-8",
        errors="replace"
    )

if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(
        encoding="utf-8",
        errors="replace"
    )

# Add the project root to Python's module search path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


import json
import re
import chromadb
from llm_generator import generate_legal_answer
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"  #IMPORTANT
#BGE → retrieval
#Cross-Encoder → reranking

PROJECT_ROOT = Path("e:/Project5").resolve()

CHROMA_PATH = PROJECT_ROOT / "data" / "chroma_db"
COLLECTION_NAME = "bns_sections"

CHUNKS_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "bns_chunks.json"
)



DENSE_TOP_K = 20
BM25_TOP_K = 100

RRF_TOP_K = 120
FINAL_TOP_K = 12

RRF_K = 60


# ============================================================
# TOKENIZER(needed for BM25)
# ============================================================

def tokenize(text):
    """
    Tokenizer used by BM25.
    """

    text = text.lower()

    return re.findall(
        r"\b[a-z0-9]+\b", ###
        text
    )


# ============================================================
# LOAD CHUNKS
# ============================================================

print("=" * 75)
print("LegalRAG - Hybrid Retrieval + Cross-Encoder Reranking")
print("=" * 75)

print("\nLoading legal chunks...")


with CHUNKS_FILE.open("r", encoding="utf-8") as file:
    chunks = json.load(file)

print(f"Total chunks loaded: {len(chunks)}")  # Should match 440


# Check whether text and content differ across all chunks
mismatched_chunks = [
    chunk["chunk_id"]
    for chunk in chunks
    if chunk.get("text") != chunk.get("content")
]

print(
    "Chunks where text and content differ:",
    len(mismatched_chunks)
)


# Diagnostic: inspect the fields available in each chunk
print("Chunk fields:", sorted(chunks[0].keys()))

print(
    "First chunk: text and content are identical:",
    chunks[0].get("text") == chunks[0].get("content")
)
#Check whether your CrossEncoder uses the same text as BM25
# Fast lookup by chunk ID

chunk_lookup = {
    chunk["chunk_id"]: chunk  ##This is a dictionary comprehension.
    for chunk in chunks
}
'''
Example format:
{
    "chunk_id_1":{whole chunk1...},
    "chunk_id_2":{whole chunk2...},
    ...
}
'''
# ============================================================
# BUILD BM25
# ============================================================

print("\nBuilding BM25 index...")

bm25_documents = []

for chunk in chunks: #looping through all 440 chunks

    document = (chunk["heading"]+" "+ chunk["text"])
    '''Example
        78. Stalking...
        +
        (i) follows a woman...
    '''

    
    bm25_documents.append(tokenize(document))#Append(add) the --tokenized-- document to the list bm25_documents

print("BM25 documents:", len(bm25_documents))

bm25 = BM25Okapi(
    bm25_documents   #This creates the BM25 search index.
)

print("BM25 index ready.")


# ============================================================
# LOAD BGE
# ============================================================

print("\nLoading BGE embedding model...")

embedding_model = SentenceTransformer(EMBEDDING_MODEL)

print("BGE model loaded.")


# ============================================================
# LOAD CROSS-ENCODER
# ============================================================

print("\nLoading Cross-Encoder...")

reranker = CrossEncoder(RERANKER_MODEL,max_length=512)

print("Cross-Encoder loaded.")


# ============================================================
# CONNECT TO CHROMADB
# ============================================================

print("\nConnecting to ChromaDB...")

client = chromadb.PersistentClient(path=str(CHROMA_PATH)) #connects to the database by Object

collection = client.get_collection(name=COLLECTION_NAME)

print("ChromaDB connected.")

##---NOTE----##
##It is connecting to the database storing the emebeddings of
# all the '440' legal chunks and not the '358' sections.So that the user can search relevant chunks based on the meaning.
 

# ============================================================
# RRF -----------(NEW IMPORTANT STEP)---------
# ============================================================

def reciprocal_rank_fusion(dense_ids,bm25_ids,k=RRF_K): #(BGE ranking, BM25 ranking, RRF constant)
    """
    Combine dense and BM25 rankings.
    RRF score:

        1 / (k + rank)  
        
        value of constant==60
    """

    scores = {}
###    RRF cares about rank, but it doesn't allow Rank 1 to completely dominate everything.
    # --------------------------------------------------------
    # Dense results[BGE results] - which are based on meaning
    # --------------------------------------------------------
    #We use 'enumerate' becuase we need to know thwe chunk_id as well as rank


    for rank, chunk_id in enumerate(dense_ids,start=1):

        if chunk_id not in scores: #This is to avoid dulpicate chunks from appearing in the final list

            scores[chunk_id] = {
                "rrf_score": 0.0,
                "dense_rank": None,
                "bm25_rank": None
            }
            '''
            Example:
            'BNS_78_Chunk_1': {
                'rrf_score': 0.0,
                'dense_rank': None,
                'bm25_rank': None
            }
            '''
        scores[chunk_id]["rrf_score"] += (
            1 / (k + rank)
        )
        #This becomes very important when the same chunk appears in both BGE and BM25.
        #In that case, its rank from BGE is added to its rank from BM25. This boosts its combined score.
        #Example:
        #If a chunk is ranked 2 in BGE and 3 in BM25:

        #BGE contribution: 1 / (60 + 2) = 0.0161
        #BM25 contribution: 1 / (60 + 3) = 0.0154

        #Total RRF score = 0.0315
        #Without RRF, it might be ranked #10 or #20 depending on exact values.
        
        #Basically, a chunk ranked #3 in BGE gets more weight than a chunk ranked #4 in BM25

        scores[chunk_id]["dense_rank"] = rank

    # --------------------------------------------------------
    # BM25 results
    # --------------------------------------------------------

    for rank, chunk_id in enumerate(bm25_ids,start=1):

        if chunk_id not in scores:

            scores[chunk_id] = {
                "rrf_score": 0.0,
                "dense_rank": None,
                "bm25_rank": None
            }

        scores[chunk_id]["rrf_score"] += (
            1 / (k + rank)
        )

        scores[chunk_id]["bm25_rank"] = rank

    # --------------------------------------------------------
    # Sort by RRF
    # --------------------------------------------------------

    return sorted (
     ##sort the dictionary based on the rrf score in descending order    #we make use of lambda(small function)
        scores.items(),#dictionary
        key=lambda item: item[1]["rrf_score"],##key by which to sort
        reverse=True##descending order
    )
##'scores' is the main dictionary that we create at the beginning of the 
# RRF function, and then we progressively fill it with every chunk's RRF 
# score and ranking information.
#And item later is simply one key-value pair taken from this scores dictionary.


def expand_related_sections(hybrid_candidates):
    """
    Add legally related section chunks to the candidate list.

    This first rule links the murder definition (Section 101)
    with its punishment provision (Section 103).
    """

    related_section_rules = {
        "101": ["103"]
    }

    # Identify sections already present in the hybrid candidates.
    candidate_sections = {
        str(chunk_lookup[chunk_id].get("section_number", "")).strip()
        for chunk_id, _ in hybrid_candidates
    }

    # Find related sections that should also be considered.
    sections_to_add = set()

    for source_section, related_sections in related_section_rules.items():
        if source_section in candidate_sections:
            sections_to_add.update(related_sections)

    expanded_candidates = list(hybrid_candidates)

    # Track existing chunk IDs to prevent duplicates.
    existing_ids = {
        chunk_id for chunk_id, _ in expanded_candidates
    }

    # Add chunks from related sections that are not already candidates.
    for chunk in chunks:
        chunk_id = chunk["chunk_id"]
        section_number = str(chunk.get("section_number", "")).strip()

        if section_number in sections_to_add and chunk_id not in existing_ids:
            expanded_candidates.append((
                chunk_id,
                {
                    "rrf_score": 0.0,
                    "dense_rank": None,
                    "bm25_rank": None
                }
            ))

            existing_ids.add(chunk_id)

    return expanded_candidates





# ============================================================
# USER COMPLAINT
# ============================================================

complaint = input("\nEnter your complaint: ").strip()


if not complaint:

    raise ValueError("Complaint cannot be empty.")


# ============================================================
# STEP 1 — BGE DENSE RETRIEVAL
# ============================================================

print(
    "\n[1/4] Running BGE dense retrieval..."
)

query_embedding = embedding_model.encode_query(
    complaint,
    normalize_embeddings=True
)

dense_results = collection.query(
    query_embeddings=[query_embedding.tolist()],
    n_results=DENSE_TOP_K,  ##(20)
    include=[
        "documents",
        "metadatas",
        "distances"
    ]
)

dense_ids = dense_results["ids"][0]
#This gives us
'''
[
    "BNS_78_CHUNK_1",
    "BNS_217_CHUNK_2",
    "BNS_138_CHUNK_1",
    ...
]
'''

dense_distances = dense_results["distances"][0]
'''
[
    0.257,
    0.312,
    0.334,
    ...
]
'''


# Dense distance lookup

dense_distance_lookup = {
    chunk_id: distance
    for chunk_id, distance in zip(
        dense_ids,
        dense_distances
    )
}
#This gives us
'''
{
    "BNS_78_CHUNK_1": 0.257,
    "BNS_217_CHUNK_2": 0.312,
    "BNS_138_CHUNK_1": 0.334,
    ...
}
'''

print(
    f"Dense candidates: {len(dense_ids)}"
)


# ============================================================
# STEP 2 — BM25
# ============================================================

print(
    "\n[2/4] Running BM25 retrieval..."
)

query_tokens = tokenize(complaint) 
##re.findall(
#    r"\b[a-z0-9]+\b",
#   text
#)

bm25_scores = bm25.get_scores(query_tokens)
#BM25 calculates a score for every chunk from the one created earlier
#bm25 = BM25Okapi(
#    bm25_documents
#)


# Sort all chunks by BM25 score, highest first.
sorted_bm25_indices = sorted(
    range(len(bm25_scores)),
    key=lambda index: bm25_scores[index],
    reverse=True
)

# Keep only chunks with positive BM25 scores.
bm25_indices = [
    index
    for index in sorted_bm25_indices
    if bm25_scores[index] > 0
][:BM25_TOP_K]
# Sort all chunk positions by BM25 score and keep the top BM25_TOP_K candidates.
#BM25 contributes only chunks with positive scores to the hybrid search. Dense retrieval still contributes semantically relevant candidates, including chunks BM25 may miss.

bm25_ids = []

bm25_score_lookup = {}


for index in bm25_indices:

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

# Diagnostic: inspect Section 109 in dense and BM25 retrieval

all_bm25_sorted_indices = sorted(
    range(len(bm25_scores)),
    key=lambda index: bm25_scores[index],
    reverse=True
)

bm25_full_rank_lookup = {
    chunks[index]["chunk_id"]: rank
    for rank, index in enumerate(
        all_bm25_sorted_indices,
        start=1
    )
}

dense_rank_lookup = {
    chunk_id: rank
    for rank, chunk_id in enumerate(dense_ids, start=1)
}

section_109_chunks = [
    chunk for chunk in chunks
    if str(chunk.get("section_number", "")).strip() == "109"
]

print("\n===== SECTION 109 RETRIEVAL DIAGNOSTIC =====")

if not section_109_chunks:
    print("No chunks with section_number 109 found in the JSON.")
    
for chunk in section_109_chunks:
    chunk_id = chunk["chunk_id"]

    print(f"\nChunk ID: {chunk_id}")
    print(f"Heading: {chunk.get('heading', '')}")
    print(
        "BM25 full rank:",
        bm25_full_rank_lookup.get(chunk_id, "Not found")
    )
    print(
        f"In BM25 top {BM25_TOP_K}:",
        chunk_id in bm25_ids
    )
    print(
        "Dense rank:",
        dense_rank_lookup.get(chunk_id, "Not in dense top 20")
    )
    print("Text preview:", repr(chunk.get("text", "")[:200]))
    print("Content preview:", repr(chunk.get("content", "")[:200]))

print("===== END SECTION 109 DIAGNOSTIC =====\n")



print(f"BM25 candidates: {len(bm25_ids)}")
print("\nBM25 TOP 20 RESULTS (display only; BM25 still retrieves top 100)")

for rank, index in enumerate(bm25_indices[:20], start=1):
    chunk = chunks[index]

    print(
        f"Rank: {rank} | "
        f"Chunk: {chunk['chunk_id']} | "
        f"Section: {chunk['section_number']} | "
        f"Score: {bm25_scores[index]:.4f} | "
        f"Heading: {chunk['heading'][:100]}"
    )
print("Total BM25 scores:", len(bm25_scores))
print("BM25_TOP_K value:", BM25_TOP_K)
print("BM25 indices selected:", len(bm25_indices))

# ============================================================
# STEP 3 — RRF HYBRID SEARCH
# ============================================================

print(
    "\n[3/4] Running Reciprocal Rank Fusion..."
)

rrf_results = reciprocal_rank_fusion(
    dense_ids,
    bm25_ids
)


# Keep the top RRF_TOP_K fused candidates for Cross-Encoder reranking.

hybrid_candidates = rrf_results[:RRF_TOP_K]

hybrid_candidates = expand_related_sections(hybrid_candidates)


# Diagnostic: check whether Section 109 reaches the reranker
section_109_candidate_ids = [
    chunk_id
    for chunk_id, _ in hybrid_candidates
    if str(
        chunk_lookup[chunk_id].get("section_number", "")
    ).strip() == "109"
]

print(
    "Section 109 chunks sent to CrossEncoder:",
    section_109_candidate_ids or "NONE"
)


print(
    f"Hybrid candidates for reranking: "
    f"{len(hybrid_candidates)}"
)


# ============================================================
# STEP 4 — CROSS-ENCODER
# ============================================================
##Cross-Encoder asks a more direct question:
#"How relevant is this legal chunk to this exact complaint?"
print(
    "\n[4/4] Running Cross-Encoder reranking..."
)


pairs = []

candidate_ids = []


for chunk_id, rrf_data in hybrid_candidates:

    chunk = chunk_lookup[chunk_id]

    # Pair:
    # [user complaint, legal passage]

    pairs.append([
        complaint,
        chunk["content"]
    ])

    candidate_ids.append(
        chunk_id
    )


# Predict Cross-Encoder scores

reranker_scores = reranker.predict(pairs,show_progress_bar=True)
'''
Model examines each pair independently:

Similarity(complaint, chunk_1)
Similarity(complaint, chunk_2)
Similarity(complaint, chunk_3)

Output: a relevance score for each chunk.
'''

# ============================================================
# BUILD FINAL RESULTS
# ============================================================

final_results = []

# Convert RRF results to a dictionary
# for fast lookup.

rrf_lookup = {
    chunk_id: data
    for chunk_id, data
    in hybrid_candidates
}
'''
Example:

"BNS_78_CHUNK_1": {
    "rrf_score": 0.032522,
    "dense_rank": 1,
    "bm25_rank": 2
}
'''

for chunk_id, score in zip(candidate_ids,reranker_scores):

    chunk = chunk_lookup[
        chunk_id             ##Find the complete legal chunk whose ID is 'chunk_id'.
    ]
    rrf_data = rrf_lookup[chunk_id]           ##Get RRF-calculated data for this chunk.


    final_results.append({

        "chunk_id":
            chunk_id,

        "section_number":
            chunk["section_number"],

        "chunk_index":
            chunk["chunk_index"],

        "heading":
            chunk["heading"],

        "text":
            chunk["text"],

        "page_start":
            chunk["page_start"],

        "page_end":
            chunk["page_end"],

        "reranker_score":
            float(score),

        "rrf_score":
            float(
                rrf_data["rrf_score"]
            ),

        "dense_rank":
            rrf_data["dense_rank"],

        "bm25_rank":
            rrf_data["bm25_rank"],

        "dense_distance":
            dense_distance_lookup.get(
                chunk_id
            ),

        "bm25_score":
            bm25_score_lookup.get(
                chunk_id
            )
    })
'''
Example:

chunk_lookup = {
    "BNS_78_CHUNK_1": {
        "section_number": "78",
        "chunk_index": 1,
        "text": "Full text of the BNS chunk...",
        "page_start": 41,
        "page_end": 41
    }
}
'''


'''
rrf_lookup = {
    "BNS_78_CHUNK_1": {
        "rrf_score": 1.0000,
        "dense_rank": 1,
        "bm25_rank": 3
    },
    "BNS_217_CHUNK_2": {
        "rrf_score": 0.023809,
        "dense_rank": 2,
        "bm25_rank": None
    },
    #
}
'''


   
'''
{
    "chunk_id": "BNS_78_CHUNK_1",
    "section_number": 78,
    "chunk_index": 1,
    "heading": "Sale by unauthorized person",
    "text": "(1) where an unauthorized person"
            "has disposed of goods, the buyer acquires the same title as if the person had been duly authorized.",
    "page_start": 15,
    "page_end": 15,
    "reranker_score": 0.8342,
    "rrf_score": 1.0000,
    "dense_rank": 1,
    "bm25_rank": 3,
    "dense_distance": 0.257,
    "bm25_score": 5.23
}
'''

# ============================================================
# SORT BY CROSS-ENCODER SCORE
# ============================================================

final_results.sort(

    key=lambda result:
        result["reranker_score"],

    reverse=True
)

# Diagnostic: find Section 109 after CrossEncoder reranking

section_109_results = [
    (rank, result)
    for rank, result in enumerate(final_results, start=1)
    if str(result.get("section_number", "")).strip() == "109"
]

print("\n===== SECTION 109 CROSS-ENCODER DIAGNOSTIC =====")

if section_109_results:
    for rank, result in section_109_results:
        print("CrossEncoder rank:", rank)
        print("Chunk ID:", result["chunk_id"])
        print("CrossEncoder score:", result["reranker_score"])
        print("RRF score:", result["rrf_score"])
else:
    print("Section 109 is missing from final_results.")

print("===== END CROSS-ENCODER DIAGNOSTIC =====\n")


# Diagnostic: inspect the top 12 CrossEncoder results
print("\n===== TOP 12 CROSS-ENCODER RESULTS =====")

for rank, result in enumerate(final_results[:12], start=1):
    print(
        f"Rank: {rank} | "
        f"Section: {result['section_number']} | "
        f"Chunk: {result['chunk_id']} | "
        f"Score: {result['reranker_score']:.6f} | "
        f"Heading: {result['heading']}"
    )

print("===== END TOP 12 RESULTS =====\n")

# ============================================================
# DISPLAY FINAL RESULTS
# ============================================================

print("\n" + "=" * 75)

print("FINAL CROSS-ENCODER RERANKED RESULTS")

print("=" * 75)


for rank, result in enumerate(
    final_results[:FINAL_TOP_K],  ##FINAL_TOP_K=5##
    start=1
):

    print("\n" + "-" * 75)

    print(f"FINAL RANK       : {rank}")

    print(f"Chunk ID         : {result['chunk_id']}")

    print(
        f"Section          : {result['section_number']}"
    )

    print(
        f"Chunk            : {result['chunk_index']}"
    )

    print(
        f"Heading          : {result['heading']}"
    )

    print(
        f"Pages            : "
        f"{result['page_start']}-"
        f"{result['page_end']}"
    )

    print(
        f"Cross-Encoder    : "
        f"{result['reranker_score']:.6f}"
    )

    print(
        f"RRF Score        : "
        f"{result['rrf_score']:.6f}"
    )

    print(
        f"Dense Rank       : "
        f"{result['dense_rank']}"
    )

    print(
        f"BM25 Rank        : "
        f"{result['bm25_rank']}"
    )

    if result["dense_distance"] is not None:

        print(
            f"Dense Distance   : "
            f"{result['dense_distance']:.6f}"
        )

    else:

        print(
            "Dense Distance   : Not retrieved"
        )


    if result["bm25_score"] is not None:

        print(
            f"BM25 Score       : "
            f"{result['bm25_score']:.6f}"
        )

    else:

        print(
            "BM25 Score       : Not retrieved"
        )


    print(
        "\nProvision:"
    )

    print(
        result["text"]
    )


print(
    "\n" + "=" * 75
)

print(
    "Cross-Encoder reranking completed.")

print(
    "=" * 75
)
# ============================================================
# STEP 5 — LLM GENERATION
# ============================================================

print("\n" + "=" * 75)
print("LLM-GENERATED LEGAL INFORMATION")
print("=" * 75)


# ============================================================
# STEP 5 — BUILD LLM CONTEXT WITH RELATED PROVISIONS
# ============================================================

# Keep the normal top-five Cross-Encoder results.
llm_results = final_results[:FINAL_TOP_K]

# Track chunk IDs already included in the LLM context.
included_chunk_ids = {
    result["chunk_id"] for result in llm_results
}

# Get the sections present in the normal top-five results.
top_section_numbers = {
    str(result["section_number"]).strip()
    for result in llm_results
}

# Conditional related-section rule: this is considered only when Section 101
# is present in the normal top-five results; it does not run for every complaint.
related_section_rules = {
    "101": ["103"]  # Murder definition -> murder punishment
}

# Add a related provision only when its source section
# appears in the normal top-five results.
for source_section, related_sections in related_section_rules.items():

    if source_section not in top_section_numbers:
        continue

    for related_section in related_sections:
        
    # Skip sections that are already included in the LLM context.
        if any(
        str(result["section_number"]).strip() == related_section
        for result in llm_results
        ):
            continue


        # final_results is already sorted by Cross-Encoder score.
        # Therefore, next() selects the highest-ranked available
        # chunk belonging to the related section.
        related_result = next(
            (
                result
                for result in final_results
                if str(result["section_number"]).strip()
                == related_section
                and result["chunk_id"] not in included_chunk_ids
            ),
            None
        )

        if related_result is not None:
            llm_results.append(related_result)
            included_chunk_ids.add(related_result["chunk_id"])

            print(
                f"Added related Section {related_section} "
                f"to LLM context: {related_result['chunk_id']}"
            )

        else:
            print(
                f"WARNING: Section {related_section} "
                "was not found in the reranked candidates."
            )

print(
    "\nSections supplied to the LLM:",
    sorted({
        str(result["section_number"]).strip()
        for result in llm_results
    })
)

# Generate the legal information using the expanded context.
llm_answer = generate_legal_answer(
    complaint=complaint,
    retrieved_results=llm_results
)




print(llm_answer)


'''
Your code uses these lookup dictionaries:
chunk_lookup------Give me the actual legal chunk.
rrf_lookup--------Give me the RRF information for this chunk.
bm25_score_lookup-----Give me the original BM25 score for this chunk.
dense_distance_lookup---Give me the original BGE/Chroma distance for this chunk.

That is a very good design because all four systems can be connected using the common key:
chunk_id
'''