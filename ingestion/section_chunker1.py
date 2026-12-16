import json
import re
from pathlib import Path


INPUT_FILE = Path("data/processed/bns_sections.json")
OUTPUT_FILE = Path("data/processed/bns_chunks.json")

# BGE-base supports up to 512 tokens.
# We keep chunks comfortably below that.
MAX_WORDS = 280

# Used only when a legal unit is too large.
OVERLAP_WORDS = 35


# ============================================================
# LOAD
# ============================================================

def load_sections():
    with INPUT_FILE.open("r", encoding="utf-8") as file:
        return json.load(file)


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(text):
    """
    Clean PDF extraction artifacts while preserving
    meaningful legal structure.
    """

    lines = text.splitlines()

    cleaned_lines = []

    for line in lines:
        line = line.strip()

        if not line:
            continue

        # Remove lines containing only page numbers.
        if re.fullmatch(r"\d+", line):
            continue

        cleaned_lines.append(line)

    # Join wrapped PDF lines.
    text = " ".join(cleaned_lines)

    # Normalize whitespace.
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ============================================================
# LEGAL UNIT SPLITTER
# ============================================================
def split_legal_units(text):
    """
    Split a legal section at meaningful structural boundaries.

    Examples:

        (1)
        (2)
        (a)
        (b)
        Explanation.
        Explanation 1.
        Illustration.

    We do NOT blindly split every N characters.
    """

    pattern = re.compile(
        r"""
        (?=
            \(\d+\)\s+
            |
            \([a-z]\)\s+
            |
            \([ivxlcdm]+\)\s+
            |
            Explanation(?:\s+\d+)?\.
            |
            Explanation(?:\s+\d+)?\.—
            |
            Illustration\.
        )
        """,
        re.IGNORECASE | re.VERBOSE,
    )

    units = pattern.split(text)

    units = [
        unit.strip()
        for unit in units
        if unit.strip()
    ]

    return units


# ============================================================
# SENTENCE SPLITTER
# ============================================================
def split_large_unit(unit):
    """
    If a legal unit is still too large,
    split it approximately by sentences.
    """

    sentences = re.split(
        r"(?<=[.!?])\s+",
        unit
    )

    sentences = [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]

    return sentences


# ============================================================
# WORD CHUNKING
# ============================================================

def hard_split_words(text, max_words=MAX_WORDS):
    """
    Final fallback for extremely large legal units.
    """

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = min(
            start + max_words,
            len(words)
        )

        chunk_words = words[start:end]

        chunks.append(
            " ".join(chunk_words)
        )

        if end >= len(words):
            break

        # Small overlap to preserve continuity.
        start = end - OVERLAP_WORDS

    return chunks


# ============================================================
# BUILD CHUNKS
# ============================================================

def build_section_chunks(section):

    section_number = section["section_number"]
    heading = section["heading"]
    text = clean_text(section["text"])

    if not text:
        parts = re.split(r"[—–\-]{1,2}", heading, maxsplit=1)
        if len(parts) == 2 and parts[1].strip():
            heading = parts[0].strip()
            text = clean_text(parts[1])
        else:
            text = clean_text(heading)
    legal_units = split_legal_units(text)

    chunks = []

    current_parts = []
    current_word_count = 0

    def flush_current():
        nonlocal current_parts
        nonlocal current_word_count

        if not current_parts:
            return

        body = " ".join(current_parts).strip()

        chunks.append(body)

        current_parts = []
        current_word_count = 0

    for unit in legal_units:

        unit_words = unit.split()
        unit_word_count = len(unit_words)

        # ----------------------------------------------------
        # Normal-sized legal unit
        # ----------------------------------------------------

        if unit_word_count <= MAX_WORDS:

            if (
                current_word_count + unit_word_count
                <= MAX_WORDS
            ):
                current_parts.append(unit)
                current_word_count += unit_word_count

            else:
                flush_current()

                current_parts.append(unit)
                current_word_count = unit_word_count

        # ----------------------------------------------------
        # Large legal unit
        # ----------------------------------------------------

        else:

            flush_current()

            smaller_units = split_large_unit(unit)

            temp_parts = []
            temp_words = 0

            for sentence in smaller_units:

                sentence_words = len(
                    sentence.split()
                )

                if (
                    temp_words + sentence_words
                    <= MAX_WORDS
                ):

                    temp_parts.append(sentence)
                    temp_words += sentence_words

                else:

                    if temp_parts:
                        chunks.append(
                            " ".join(temp_parts)
                        )

                    temp_parts = [sentence]
                    temp_words = sentence_words

            if temp_parts:

                temp_text = " ".join(temp_parts)

                # Still extremely large?
                if len(temp_text.split()) > MAX_WORDS:

                    chunks.extend(
                        hard_split_words(temp_text)
                    )

                else:

                    chunks.append(temp_text)

    flush_current()

    # --------------------------------------------------------
    # Convert to final chunk objects
    # --------------------------------------------------------

    final_chunks = []

    for chunk_index, chunk_text in enumerate(
        chunks,
        start=1
    ):

        # Add section identity to every chunk.
        # This helps semantic retrieval understand
        # where the passage belongs.

        content = (
            f"Act: {section['act']}\n"
            f"Section: {section_number}\n"
            f"Heading: {heading}\n"
            f"Provision: {chunk_text}"
        )

        final_chunks.append({

            "chunk_id":
                f"BNS_{section_number}_CHUNK_{chunk_index}",

            "section_number":
                section_number,

            "heading":
                heading,

            "act":
                section["act"],

            "chunk_index":
                chunk_index,

            "text":
                chunk_text,

            "content":
                content,

            "page_start":
                section["page_start"],

            "page_end":
                section["page_end"],
        })

    return final_chunks


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("LegalRAG - Legal Aware Chunker")
    print("=" * 70)

    sections = load_sections()

    print(
        f"\nSections loaded: {len(sections)}"
    )

    all_chunks = []

    for section in sections:

        section_chunks = build_section_chunks(section)

        all_chunks.extend(section_chunks)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_chunks,
            file,
            ensure_ascii=False,
            indent=2
        )

    print(
        f"\nTotal chunks created: {len(all_chunks)}"
    )

    print(
        f"Saved to: {OUTPUT_FILE}"
    )

    print("\nFirst 10 chunks:\n")

    for chunk in all_chunks[:10]:

        print("-" * 70)

        print(
            f"Chunk ID: {chunk['chunk_id']}"
        )

        print(
            f"Section: {chunk['section_number']}"
        )

        print(
            f"Chunk Index: {chunk['chunk_index']}"
        )

        print(
            f"Words: {len(chunk['text'].split())}"
        )

        print(
            f"Pages: "
            f"{chunk['page_start']}-"
            f"{chunk['page_end']}"
        )

        print(
            f"\n{chunk['content'][:1000]}"
        )


if __name__ == "__main__":
    main()