from pathlib import Path
import re
import unicodedata

import pandas as pd
from pypdf import PdfReader


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

PDF_FILES = {
    "BJP": RAW_DATA_DIR / "BJP 2024.pdf",
    "Congress": RAW_DATA_DIR / "Congress 2024.pdf",
    "CPIM": RAW_DATA_DIR / "CPIM 2024.pdf",
    "TMC": RAW_DATA_DIR / "TMC 2024.pdf",
}


# These starting pages skip covers, contents pages, and long introductory material.
START_PAGES = {
    "BJP": 14,
    "Congress": 7,
    "CPIM": 22,
    "TMC": 11,
}


POLICY_KEYWORDS = {
    "economy": ["economy", "economic", "growth", "tax", "investment", "business", "market", "inflation"],
    "employment": ["job", "jobs", "employment", "unemployment", "skill", "livelihood", "apprenticeship"],
    "health": ["health", "hospital", "medicine", "medical", "doctor", "nutrition", "healthcare"],
    "education": ["education", "school", "teacher", "student", "university", "scholarship"],
    "agriculture": ["farmer", "farmers", "agriculture", "crop", "msp", "irrigation", "rural"],
    "welfare": ["welfare", "poor", "poverty", "ration", "housing", "benefit", "social security"],
    "governance": ["governance", "constitution", "democracy", "rights", "law", "corruption"],
    "infrastructure": ["infrastructure", "road", "railway", "highway", "airport", "transport", "urban"],
    "climate": ["climate", "environment", "pollution", "forest", "water", "renewable", "sustainable"],
    "social_justice": ["caste", "dalit", "adivasi", "minority", "reservation", "sc", "st", "obc"],
}


NOISE_WORDS = [
    "manifesto 2024",
    "table of contents",
    "election manifesto",
    "all india trinamool congress",
    "bharatiya janata party",
    "indian national congress",
    "communist party of india",
]


def clean_text(text):
    """Fix common PDF extraction problems."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("₹", "Rs ")
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    text = text.replace("–", "-").replace("—", "-")
    text = re.sub(r"\(cid:\d+\)", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def count_words(text):
    return len(re.findall(r"\b[A-Za-z][A-Za-z]+\b", text))


def is_noise(line):
    """Remove headers, page numbers, and table-of-contents fragments."""
    if not line:
        return True

    lower = line.lower()
    if re.fullmatch(r"\d{1,3}", line):
        return True
    if any(word in lower for word in NOISE_WORDS):
        return True
    if "....." in line:
        return True
    return False


def looks_garbled(text):
    """Catch obvious broken PDF text such as suppoWret or very long fused words."""
    words = re.findall(r"\b\S+\b", text)
    internal_caps = sum(1 for word in words if re.search(r"[a-z][A-Z][a-z]", word))
    long_words = sum(1 for word in words if len(re.sub(r"[^A-Za-z]", "", word)) >= 16)
    return internal_caps >= 2 or long_words >= 4


def label_policy_area(text):
    """Give a simple weak label based on keyword matches."""
    lower = " " + text.lower() + " "
    scores = {}

    for label, keywords in POLICY_KEYWORDS.items():
        score = 0
        for keyword in keywords:
            if re.search(rf"\b{re.escape(keyword)}s?\b", lower):
                score += 1
        scores[label] = score

    best_label = max(scores, key=scores.get)
    if scores[best_label] == 0:
        return "general"
    return best_label


def save_paragraph(rows, party, page_number, paragraph):
    paragraph = clean_text(paragraph)
    words = count_words(paragraph)

    if words < 25 or words > 180:
        return
    if looks_garbled(paragraph):
        return

    rows.append(
        {
            "doc_id": f"{party.lower()}_{len(rows) + 1:04d}",
            "party": party,
            "year": 2024,
            "page": page_number,
            "policy_area": label_policy_area(paragraph),
            "word_count": words,
            "text": paragraph,
        }
    )


def extract_manifesto_rows(party, pdf_path, start_page):
    """Extract paragraph-level rows from one manifesto PDF."""
    reader = PdfReader(str(pdf_path))
    rows = []
    paragraph_lines = []

    for page_number, page in enumerate(reader.pages, start=1):
        if page_number < start_page:
            continue

        page_text = page.extract_text() or ""
        lines = page_text.splitlines()

        for line in lines:
            line = clean_text(line)
            line = re.sub(r"^[^A-Za-z0-9]+", "", line)

            if is_noise(line):
                continue

            paragraph_lines.append(line)
            current_text = " ".join(paragraph_lines)

            sentence_ended = line.endswith((".", "!", "?"))
            enough_words = count_words(current_text) >= 35
            too_long = count_words(current_text) >= 130

            if (sentence_ended and enough_words) or too_long:
                save_paragraph(rows, party, page_number, current_text)
                paragraph_lines = []

        if paragraph_lines:
            save_paragraph(rows, party, page_number, " ".join(paragraph_lines))
            paragraph_lines = []

    return rows


def make_balanced_dataset(df):
    """Sample the same number of rows from each party."""
    smallest_party_size = df["party"].value_counts().min()
    balanced_parts = []

    for party, group in df.groupby("party"):
        balanced_parts.append(group.sample(n=smallest_party_size, random_state=42))

    return pd.concat(balanced_parts).sort_values(["party", "page"]).reset_index(drop=True)


def main():
    all_rows = []

    for party, pdf_path in PDF_FILES.items():
        if not pdf_path.exists():
            raise FileNotFoundError(
                f"Missing PDF: {pdf_path}\n"
                f"Put the four manifesto PDFs inside this folder: {RAW_DATA_DIR}"
)

        print(f"Extracting {party}...")
        rows = extract_manifesto_rows(party, pdf_path, START_PAGES[party])
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    df = df.drop_duplicates(subset=["party", "text"]).reset_index(drop=True)

    output_dir = PROJECT_ROOT / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    full_path = output_dir / "manifestos_full.csv"
    balanced_path = output_dir / "manifestos_balanced.csv"
    summary_path = output_dir / "dataset_summary.csv"

    balanced_df = make_balanced_dataset(df)
    summary = df.groupby(["party", "policy_area"]).size().reset_index(name="rows")

    df.to_csv(full_path, index=False)
    balanced_df.to_csv(balanced_path, index=False)
    summary.to_csv(summary_path, index=False)

    print(f"Saved full dataset: {full_path} ({len(df)} rows)")
    print(f"Saved balanced dataset: {balanced_path} ({len(balanced_df)} rows)")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()

