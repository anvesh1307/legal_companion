from pathlib import Path
import json
import pymupdf

PDF_PATH = Path("data/raw/bns_2023.pdf")
OUTPUT_PATH = Path("data/processed/bns_pages.json")


# ============================================================
# PDF TEXT EXTRACTION
# ============================================================

def extract_pdf_pages(pdf_path):
    """
    Extract text from every page of a PDF.

    Returns:
        list: A list containing page number and extracted text.
    """

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    document = pymupdf.open(pdf_path)

    pages = []

    for page_number, page in enumerate(document, start=1):

        text = page.get_text("text").strip()

        pages.append({
            "page_number": page_number,
            "text": text
        })

    document.close()

    return pages


# ============================================================
# SAVE EXTRACTED TEXT
# ============================================================

def save_pages(pages, output_path):
    """
    Save extracted PDF pages as JSON.
    """

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            pages,
            file,
            ensure_ascii=False,
            indent=2
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("LegalRAG - BNS PDF Processor")
    print("=" * 60)

    print("\nPDF:")
    print(PDF_PATH)

    print("\nExtracting text...")

    pages = extract_pdf_pages(PDF_PATH)

    print(f"Pages extracted: {len(pages)}")

    save_pages(
        pages,
        OUTPUT_PATH
    )

    print("\nExtracted text saved to:")
    print(OUTPUT_PATH)

    print("\nProcessing completed successfully!")


# ============================================================
# RUN PROGRAM
# ============================================================

if __name__ == "__main__":
    main()