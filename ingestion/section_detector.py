from pathlib import Path
import json
import re


# Location of the extracted BNS pages
INPUT_PATH = Path("data/processed/bns_pages.json")


# Pattern for lines such as:
# 1. Short title, commencement and application.
# 2. Definitions.
# 3. General explanations.
SECTION_PATTERN = re.compile(
    r"^\s*(\d{1,3})\.\s+[A-Z][A-Za-z]"  ##REGEX
)


def load_pages():
    """Load the extracted pages from JSON."""
    with INPUT_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def main():
    pages = load_pages()

    print("=" * 70)
    print("BNS SECTION DETECTOR")
    print("=" * 70)

    for page in pages:
        page_number = page["page_number"]

        # Split the page text into individual lines
        lines = page["text"].splitlines()

        for line in lines:
            line = line.strip()

            # Check whether this line looks like a section heading
            match = SECTION_PATTERN.match(line)

            if match:
                section_number = match.group(1)

                print(
                    f"Page {page_number:>3} | "
                    f"Section {section_number:>3} | "
                    f"{line[:120]}"
                )


if __name__ == "__main__":
    main()