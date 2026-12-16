import json
import re


INPUT_FILE = "data/processed/bns_pages.json"
OUTPUT_FILE = "data/processed/bns_sections.json"

ACT_NAME = "Bharatiya Nyaya Sanhita, 2023"


# Matches section headings such as:
# 1. Short title...
# 3. General explanations...
# 255.—Public servant...
SECTION_PATTERN = re.compile(
    r"^\s*(\d{1,3})[.\-–—]+\s*(?=[A-Z])"
)


def extract_sections(pages):

    sections = []
    current_section = None
    final_section_found = False

    for page in pages:

        page_number = page["page_number"]

        # Ignore Table of Contents
        if page_number < 16:
            continue

        # If Section 358 was found on a previous page, stop collecting.
        if final_section_found:
            if current_section is not None:
                current_section["text"] = "\n".join(
                    current_section["text"]
                ).strip()
                sections.append(current_section)
            return sections

        text = page["text"]
        lines = text.splitlines()

        for line in lines:

            match = SECTION_PATTERN.match(line)

            if match:

                section_number = match.group(1)

                # Keep numbered lines above 358 as normal body text instead of dropping them.
                if int(section_number) > 358:
                    if current_section is not None:
                        current_section["text"].append(line)
                        current_section["page_end"] = page_number
                    continue

                # Final BNS section
                if section_number == "358":
                    if current_section is not None:
                        current_section["text"] = "\n".join(
                            current_section["text"]
                        ).strip()
                        sections.append(current_section)

                    current_section = {
                        "section_number": section_number,
                        "heading": line.strip(),
                        "text": [],
                        "page_start": page_number,
                        "page_end": page_number,
                        "act": ACT_NAME
                    }

                    final_section_found = True
                    continue

                # Save previous section and start new one
                if current_section is not None:
                    current_section["text"] = "\n".join(
                        current_section["text"]
                    ).strip()
                    sections.append(current_section)

                current_section = {
                    "section_number": section_number,
                    "heading": line.strip(),
                    "text": [],
                    "page_start": page_number,
                    "page_end": page_number,
                    "act": ACT_NAME
                }

            elif current_section is not None:
                current_section["text"].append(line)
                current_section["page_end"] = page_number

    if current_section is not None:
        current_section["text"] = "\n".join(
            current_section["text"]
        ).strip()
        sections.append(current_section)

    return sections


def main():

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        pages = json.load(file)

    sections = extract_sections(pages)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            sections,
            file,
            indent=4,
            ensure_ascii=False
        )

    extracted_nums = {int(s["section_number"]) for s in sections}
    missing = sorted(set(range(1, 359)) - extracted_nums)

    print(f"Total sections extracted: {len(sections)}")
    print(f"Missing sections (1-358): {missing if missing else 'None'}")
    print(f"Saved to: {OUTPUT_FILE}")

    print("\nFirst 5 sections:\n")

    for section in sections[:5]:
        print(
            f"Section {section['section_number']} | "
            f"Pages {section['page_start']}-{section['page_end']}"
        )
        print(f"Heading: {section['heading']}\n")


if __name__ == "__main__":
    main()