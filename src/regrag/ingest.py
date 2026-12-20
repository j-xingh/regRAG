import csv
import json
import re
from collections import Counter
from pathlib import Path

import pymupdf

PDF_DIR = Path("data/pdfs")
OUT = Path("data/chunks.jsonl")
CHUNK_WORDS = 180
OVERLAP = 30

# Hindi letters, plus the odd accented letters that Hindi turns into
# when the PDF font is decoded wrongly
BAD_CHARS = re.compile(r"[\u0900-\u097F\u0100-\u02FF]")
DOTS = re.compile(r"\.{3,}")  # table-of-contents dot leaders


def normalise(line):
    # "Page 12" and "Page 13" both become "Page #", so repeats can be detected
    return re.sub(r"\d+", "#", line.strip())


def find_repeated_lines(all_lines, threshold=0.5):
    if len(all_lines) < 6:
        return set()  # too few pages to tell a header from real text
    counts = Counter()
    for lines in all_lines:
        counts.update({normalise(l) for l in lines if l.strip()})
    n = len(all_lines)
    return {line for line, c in counts.items()
            if c / n > threshold and (line == "#" or len(line) >= 6)}

def clean_words(lines, repeated):
    kept = [l for l in lines if normalise(l) not in repeated]
    words = " ".join(kept).split()
    return [w for w in words if not BAD_CHARS.search(w) and not DOTS.fullmatch(w)]


def chunk_words(words, size, overlap):
    chunks = []
    step = size - overlap
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        if start > 0 and len(piece) <= overlap:
            break
        chunks.append(piece)
    return chunks


with open("data/metadata.csv", newline="", encoding="utf-8-sig") as f:
    meta = list(csv.DictReader(f))

lengths = []
with open(OUT, "w", encoding="utf-8") as out:
    for row in meta:
        doc = pymupdf.open(PDF_DIR / row["file"])
        all_lines = [p.get_text().splitlines() for p in doc]
        doc.close()
        repeated = find_repeated_lines(all_lines)
        print(f"{row['file']}: removed {len(repeated)} repeating line patterns")
        for page_no, lines in enumerate(all_lines, start=1):
            words = clean_words(lines, repeated)
            if len(words) < 20:
                continue
            for n, piece in enumerate(chunk_words(words, CHUNK_WORDS, OVERLAP)):
                chunk = {
                    "chunk_id": f"{row['file']}::p{page_no}::c{n}",
                    "file": row["file"],
                    "page": page_no,
                    "text": " ".join(piece),
                    "title": row["title"],
                    "date": row["date"],
                    "status": row["status"],
                }
                out.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                lengths.append(len(piece))

print("chunks:", len(lengths))
print("min/avg/max words:", min(lengths), sum(lengths) // len(lengths), max(lengths))