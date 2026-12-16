"""Gradio interface for the Legal RAG project.

Place this file in the project root (E:\\Project5\\app.py) beside
llm_generator.py. It reuses the same retrieval configuration and steps as
retrieval/hybrid_reranker.py, but keeps them inside callable functions so
Gradio does not trigger a terminal input() prompt on import.
"""
import gradio as gr
import spaces
import spaces
import json
import os
import re
from pathlib import Path

import chromadb
import gradio as gr
import spaces
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from llm_generator import generate_legal_answer


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

CHROMA_PATH = PROJECT_ROOT / "data" / "chroma_db"
COLLECTION_NAME = "bns_sections"
CHUNKS_FILE = PROJECT_ROOT / "data" / "processed" / "bns_chunks.json"

EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"

DENSE_TOP_K = 20
BM25_TOP_K = 100
RRF_TOP_K = 120
FINAL_TOP_K = 12
RRF_K = 60

# Load a .env file from the project root, if present. The API key is never
# printed or displayed by this application.
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

port = int(os.getenv("GRADIO_PORT", "7860"))
print(f"Starting Legal RAG Gradio app on port: {port}")


# ============================================================
# TOKENIZER AND HYBRID RANKING HELPERS
# ============================================================

def tokenize(text: str) -> list[str]:
    ##Tokenize text for the existing BM25 retrieval setup.
    return re.findall(r"\b[a-z0-9]+\b", text.lower())
    ##[a-z0-9]+ means one or more lowercase English letters or digits
    ##\b is a word boundary
    ##.lower() converts the text to lowercase


def reciprocal_rank_fusion(dense_ids, bm25_ids, k: int = RRF_K):
    ##Combine 'Dense' and 'BM25' rankings using Reciprocal Rank Fusion.
    scores = {}
    ##scores is a dictionary that will store the RRF scores of each chunk_id.
    
    ##The following loop iterates through the 'Dense' embeddings
    #  and calculates the RRF score for each chunk_id.
    for rank, chunk_id in enumerate(dense_ids, start=1):
        if chunk_id not in scores:
            scores[chunk_id] = {
                "rrf_score": 0.0,
                "dense_rank": None,
                "bm25_rank": None,
            }
        scores[chunk_id]["rrf_score"] += 1 / (k + rank)
        scores[chunk_id]["dense_rank"] = rank
    #Same for 'BM25'
    for rank, chunk_id in enumerate(bm25_ids, start=1):
        if chunk_id not in scores:
            scores[chunk_id] = {
                "rrf_score": 0.0,
                "dense_rank": None,
                "bm25_rank": None,
            }
        scores[chunk_id]["rrf_score"] += 1 / (k + rank)
        scores[chunk_id]["bm25_rank"] = rank

    return sorted(
        scores.items(), #scores.items() returns the dictionary's key-value pairs.
        key=lambda item: item[1]["rrf_score"], #sort by the RRF score
        reverse=True, #descending order
    )


# ============================================================
# LOAD DATA AND MODELS ONCE AT STARTUP
# ============================================================

print("Loading BNS chunks...")
if not CHUNKS_FILE.exists():
    raise FileNotFoundError(
        f"Could not find {CHUNKS_FILE}."
    )
#'with' ensures that the file is closed when reading finishes
with CHUNKS_FILE.open("r", encoding="utf-8") as file:
    chunks = json.load(file) #parses the JSON and stores its contents in chunks

if not chunks:
    raise RuntimeError(f"No chunks were found in {CHUNKS_FILE}.")

#Dictionary comprehension used to create a dictionary where
#keys are the chunk_ids and values are the corresponding chunks.
chunk_lookup = {chunk["chunk_id"]: chunk for chunk in chunks}
print(f"Loaded {len(chunks)} chunks.")

print("Building BM25 index...")
bm25_documents = [
    tokenize(f"{chunk.get('heading', '')} {chunk.get('text', '')}")
    for chunk in chunks
]
#The list comprehension collects the token lists for all chunks.
bm25 = BM25Okapi(bm25_documents)#BM25Okapi(...) builds the searchable BM25 index
print("BM25 index ready.")

#This is important: BM25 uses heading + text,
#  while the Cross-Encoder later uses content.

#=========================
#=Loading Embedding model=
#=========================
print(f"Loading embedding model: {EMBEDDING_MODEL}")
embedding_model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
print("Embedding model loaded.")

#=========================
#=Loading Cross-Encoder=
#=========================
print(f"Loading Cross-Encoder: {RERANKER_MODEL}")
reranker = CrossEncoder(RERANKER_MODEL, max_length=512, device="cpu")
print("Cross-Encoder loaded.")

#=========================
#=Connecting to ChromaDB=
#=========================
print("Connecting to the existing ChromaDB collection...")
if not CHROMA_PATH.exists():
    raise FileNotFoundError(
        f"Could not find ChromaDB folder: {CHROMA_PATH}. "
        "Run your existing vector-index build script first."
    )

client = chromadb.PersistentClient(path=str(CHROMA_PATH))
collection = client.get_collection(name=COLLECTION_NAME)

if collection.count() == 0:
    raise RuntimeError(
        f"ChromaDB collection '{COLLECTION_NAME}' is empty. "
        "Run retrieval/build_vector1.py before launching the app."
    )

print(f"ChromaDB connected ({collection.count()} stored vectors).")
print("Legal RAG components are ready.")


# ============================================================
# RELATED SECTION EXPANSION
# ============================================================
##current rule links BNS Section 101 with Section 103
def expand_related_sections(hybrid_candidates):
    """Keep the current related-section rule: BNS 101 -> BNS 103."""
    related_section_rules = {"101": ["103"]}

    candidate_sections = {
        str(chunk_lookup[chunk_id].get("section_number", "")).strip()
        for chunk_id, _ in hybrid_candidates
    }

    sections_to_add = set() #Creates an empty set to hold the sections that need to be added.
    """
    For your current rule:
    - source_section becomes "101".
    - related_sections becomes ["103"].
    """
    for source_section, related_sections in related_section_rules.items():
        if source_section in candidate_sections:
            sections_to_add.update(related_sections)

    expanded_candidates = list(hybrid_candidates) 
    ##creates a new list containing the existing candidates.
    
    existing_ids = {chunk_id for chunk_id, _ in expanded_candidates}
    ##Creates a set of chunk IDs that are already in the expanded list.
    
    for chunk in chunks:
        chunk_id = chunk["chunk_id"]
        section_number = str(chunk.get("section_number", "")).strip()

        if section_number in sections_to_add and chunk_id not in existing_ids:
            expanded_candidates.append(
                (
                    chunk_id,
                    {
                        "rrf_score": 0.0,
                        "dense_rank": None,
                        "bm25_rank": None,
                    },
                )
            )

    #These values do not mean that the chunk's actual legal relevance is zero. 
    # They mean that the chunk was added by your explicit rule rather than the original retrieval rankings.
            existing_ids.add(chunk_id)

    return expanded_candidates


# ============================================================
# COMPLAINT PROCESSING: RETRIEVAL -> RERANKING -> GENERATION
# ============================================================
@spaces.GPU
@spaces.GPU(duration=5)
def _zerogpu_healthcheck():
    return "ok"

def analyze_complaint(complaint: str):
    """Return a generated legal-information answer and its source table."""
    if not complaint or not complaint.strip():
        return [],"**Please enter a complaint before submitting.**"

    ##This removes unnecessary spaces before and after the complaint
    complaint = complaint.strip()

    try:
        # STEP 1 - Dense retrieval with BGE and the existing ChromaDB index.
        query_embedding = embedding_model.encode_query(
            complaint,
            normalize_embeddings=True,
        )
        dense_results = collection.query(query_embeddings=[query_embedding.tolist()],n_results=min(DENSE_TOP_K, collection.count()),include=["documents", "metadatas", "distances"],)
        ##collection is your existing ChromaDB collection,
        #  which contains the previously indexed statutory chunks.
        ##query() method searches that collection for 
        # entries closest to the complaint embedding under the collection's configured distance metric.

        ##''n_results=min(DENSE_TOP_K, collection.count()):''
        #This line controls the maximum number of dense-retrieval results.
        ##- DENSE_TOP_K is your configured retrieval limit.
        ##- collection.count() returns the number of records in the collection.
        ##- min() chooses whichever number is smaller.

        dense_ids = dense_results["ids"][0]


        ##Output of Step 1: an ordered list of chunk IDs retrieved by dense semantic search.
        
        # STEP 2 - BM25 keyword retrieval; keep only positive-score results.
        query_tokens = tokenize(complaint)

        bm25_scores = bm25.get_scores(query_tokens)
        ##get_scores() calculates a relevance score
        #for every document in that index against the tokenized complaint.
        
        sorted_bm25_indices = sorted(
            range(len(bm25_scores)), ##440
            key=lambda index: bm25_scores[index],  ##For each document index, use that document's BM25 score as the sorting key.
            reverse=True,
        )


        bm25_indices = [ #LIST COMPREHENSION - more concise way to create lists
            index
            for index in sorted_bm25_indices 
            if bm25_scores[index] > 0  #For every index in the sorted list,
            #keep it only if its BM25 score is greater than zero.
        ][:BM25_TOP_K]##then only take first top positive scores
        
        bm25_ids = [chunks[index]["chunk_id"] for index in bm25_indices]
        ##This builds the final list of BM25 chunk IDs by extracting the â€œchunk_idâ€ from 
        ##each chunk referenced by the bm25_indices.

        
        # STEP 3 - Fuse the two rankings and keep the top hybrid candidates.
        rrf_results = reciprocal_rank_fusion(dense_ids, bm25_ids)

        hybrid_candidates = expand_related_sections(rrf_results[:RRF_TOP_K])
        ##keeps the top RRF_TOP_K hybrid results. If this expands
        ##the list (by adding related-section chunks), the extra
        ##chunks are included with rrf_score=0.0.

        if not hybrid_candidates:
            return (
                "**No relevant statutory excerpts were retrieved.** "
                "The available evidence is insufficient for an assessment.",
                [],
            )

        # STEP 4 - Cross-Encoder reranking, using the same chunk content field
        # as the existing command-line pipeline.
        pairs = []
        candidate_ids = []
        for chunk_id, _rrf_data in hybrid_candidates:
            chunk = chunk_lookup[chunk_id]
            pairs.append([complaint, chunk["content"]])
            candidate_ids.append(chunk_id)

        reranker_scores = reranker.predict(pairs, show_progress_bar=False)
        
        #The model receives the list of complaintâ€“chunk pairs and returns one score per pair.
        #A higher score generally indicates that the model considers the pair more relevant 
        #under its learned scoring function.
        
        rrf_lookup = {chunk_id: data for chunk_id, data in hybrid_candidates}
        #This dictionary preserves the original fusion information for each chunk.
        '''
        rrf_lookup = {
        "BNS_303_0": {
            "rrf_score": 0.032,
            "dense_rank": 1,
            "bm25_rank": 2,
            }
        }
        '''
        final_results = []

        for chunk_id, score in zip(candidate_ids, reranker_scores):#zip() pairs the elements of two iterables in order.
            '''
            A â†’ 5.2
            B â†’ 1.4
            C â†’ 3.7
            '''
            chunk = chunk_lookup[chunk_id]
            rrf_data = rrf_lookup[chunk_id]
            final_results.append(
                {
                    "chunk_id": chunk_id,
                    "section_number": chunk["section_number"],
                    "chunk_index": chunk["chunk_index"],
                    "heading": chunk["heading"],
                    "text": chunk["text"],
                    "page_start": chunk["page_start"],
                    "page_end": chunk["page_end"],
                    "reranker_score": float(score),
                    "rrf_score": float(rrf_data["rrf_score"]),
                    "dense_rank": rrf_data["dense_rank"],
                    "bm25_rank": rrf_data["bm25_rank"],
                }
            )
        
        #Sort by reranker_score in descending order
        final_results.sort(
            key=lambda result: result["reranker_score"],
            reverse=True,
        )

        # Use the current configured top 12 chunks for the LLM context.
        llm_results = list(final_results[:FINAL_TOP_K])
        
        #This is a set comprehension.
        #A set stores unique values, so you obtain the IDs of chunks already selected for the LLM.
        included_chunk_ids = {result["chunk_id"] for result in llm_results}
        
        top_section_numbers = {
            str(result["section_number"]).strip() for result in llm_results
        }

        # Preserve the current conditional rule: include Section 103 when
        # Section 101 is present among the normal top results.
        related_section_rules = {"101": ["103"]}
        for source_section, related_sections in related_section_rules.items():
            if source_section not in top_section_numbers:
                continue

            for related_section in related_sections:
                if any(
                    str(result["section_number"]).strip() == related_section
                    for result in llm_results
                ):
                    continue

                related_result = next(
                    (
                        result
                        for result in final_results
                        if str(result["section_number"]).strip() == related_section
                        and result["chunk_id"] not in included_chunk_ids
                    ),
                    None,
                )
                if related_result is not None:
                    llm_results.append(related_result)
                    included_chunk_ids.add(related_result["chunk_id"])

        # STEP 5 - Ask the existing Groq generator to explain the selected text.
        answer = generate_legal_answer(
            complaint=complaint,
            retrieved_results=llm_results,
        )

        # Show which chunks were supplied to the LLM so the output is traceable.
        source_rows = [
            [
                f"BNS Section {result['section_number']}",
                result["heading"],
                f"{result['page_start']}-{result['page_end']}",
                str(result["chunk_index"]),
            ]
            for result in llm_results
        ]
        return source_rows, answer

    except Exception as exc:
        # Keep the technical detail in the terminal for troubleshooting.
        print(f"Complaint processing error ({type(exc).__name__}): {exc}")
        return (
            "**The complaint could not be processed.** Check the PowerShell "
            "terminal for the error details. Confirm that `GROQ_API_KEY` is "
            "set and that the models and ChromaDB index loaded correctly.",
            [],
        )


# ============================================================
# GRADIO INTERFACE
# ============================================================

# A restrained legal/court palette: white, charcoal, burgundy, and a muted gold accent.
# The fonts are local system fonts, so the interface does not depend on Google Fonts.
my_theme = gr.themes.Soft(
    primary_hue="rose",
    secondary_hue="amber",
    neutral_hue="slate",
    font="Segoe UI",
    font_mono="Consolas",
    radius_size="sm",
    spacing_size="md",
)

custom_css = r"""
:root {
    --color-accent: #792633;
    --court-ink: #171717;
    --court-paper: #ffffff;
    --court-offwhite: #f7f7f5;
    --court-burgundy: #792633;
    --court-gold: #b08d57;
    --court-border: #dedbd5;
}

/* Overall page: clean white background with readable system typography. */
.gradio-container {
    max-width: 100% !important;
    width: 100% !important;
    background: var(--court-paper) !important;
    color: var(--court-ink) !important;
    font-family: "Segoe UI", Arial, sans-serif !important;
}

/* Formal serif headings inspired by legal documents and court publications. */
.gradio-container h1,
.gradio-container h2,
.gradio-container h3,
.gradio-container .prose h1,
.gradio-container .prose h2,
.gradio-container .prose h3 {
    font-family: Georgia, "Times New Roman", serif !important;
    color: var(--court-ink) !important;
    letter-spacing: 0.01em;
}

.gradio-container h1 {
    border-bottom: 2px solid var(--court-gold);
    padding-bottom: 0.45em;
}

/* Use restrained borders instead of bright, rounded app-style surfaces. */
.gradio-container textarea,
.gradio-container input,
.gradio-container select {
    border-color: var(--court-border) !important;
    border-radius: 6px !important;
    background: #fff !important;
    color: var(--court-ink) !important;
}

.gradio-container textarea:focus,
.gradio-container input:focus,
.gradio-container select:focus {
    border-color: var(--court-burgundy) !important;
    box-shadow: 0 0 0 2px rgba(121, 38, 51, 0.12) !important;
}

/* Primary action button: deep burgundy with a subtle gold hover accent. */
.gradio-container button.primary,
.gradio-container button[variant="primary"],
.gradio-container input[type="submit"] {
    background: var(--court-burgundy) !important;
    border: 1px solid var(--court-burgundy) !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    border-radius: 6px !important;
}

.gradio-container button.primary:hover,
.gradio-container button[variant="primary"]:hover,
.gradio-container input[type="submit"]:hover {
    background: #5e1b26 !important;
    border-color: var(--court-gold) !important;
}

/* Source table: high-contrast heading row and quiet row separators. */
.gradio-container table thead th {
    background: #222222 !important;
    color: #ffffff !important;
    border-color: #3b3b3b !important;
    font-weight: 600 !important;
}

.gradio-container table td {
    border-color: var(--court-border) !important;
}

#legal-disclaimer 
{
    border: 1px solid #e6e0d8;
    border-left: 4px solid var(--court-burgundy);
    background: var(--court-offwhite);
    color: #303030;
    padding: 12px 14px;
    margin-top: 12px;
    border-radius: 4px;
    line-height: 1.6;
}

/* Description text color */
#app-description {
    color: #171717 !important;
}

/* FIX: Make generated legal-answer text readable */
.gradio-container .prose,
.gradio-container .prose p,
.gradio-container .prose li,
.gradio-container .prose strong,
.gradio-container .prose em,
.gradio-container .prose blockquote,
.gradio-container .prose h1,
.gradio-container .prose h2,
.gradio-container .prose h3,
.gradio-container .prose h4,
.gradio-container .prose h5,
.gradio-container .prose h6 {
    color: #171717 !important;
    opacity: 1 !important;
}

/* FIX: Markdown table body text */
.gradio-container .prose table tbody td,
.gradio-container .prose table tbody td * {
    color: #222222 !important;
    opacity: 1 !important;
    background-color: #ffffff;
}

/* Keep the table header dark with white text */
.gradio-container .prose table thead th {
    background-color: #222222 !important;
    color: #ffffff !important;
    border-color: #3b3b3b !important;
}

/* Make links visible */
.gradio-container .prose a {
    color: #792633 !important;
    text-decoration: underline;
}

"""

inter = gr.Interface(
    fn=analyze_complaint,
    inputs=gr.Textbox(
        label="Describe the complaint",
        placeholder=(
            "Example: Three people threatened me and forcibly took my wallet and phone."
        ),
        lines=6,
        max_lines=14,
    ),
    outputs=[
        gr.Dataframe(
            headers=["Source", "Section heading", "PDF pages", "Chunk index"],
            datatype=["str", "str", "str", "str"],
            label="Statutory excerpts supplied to the LLM",
            wrap=True,
        ),
        gr.Markdown(),
    ],
    title="Legal RAG - BNS 2023 Information Assistant",
    description=(
         "<div id='app-description'>"
        "Describe a possible criminal incident in India. The application searches "
        "your BNS 2023 corpus and generates preliminary legal information based on "
        "the retrieved statutory excerpts. Review the cited sections and page ranges."
    ),
    article=(
        "<div id='legal-disclaimer'><strong>Important:</strong> This tool provides "
        "preliminary legal information based on retrieved BNS 2023 text. Allegations "
        "are not proven facts. It does not determine guilt and is not a substitute "
        "for advice from a qualified legal professional.</div>"
    ),
    submit_btn="Analyze Complaint",
    clear_btn="Clear",
    live=False,  # Do not call the LLM on every keystroke.
)


if __name__ == "__main__":
    inter.launch(
        server_name="0.0.0.0", ssr_mode=False,
        server_port=port,
        share=False,
        theme=my_theme,
        css=custom_css,
    )

