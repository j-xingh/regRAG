import csv
import json
import os
import re
import sys
import time

from retrieve import build_pipeline, load_chunks

MODEL = "gemini-3.5-flash-lite"
TOP_K = 5
CACHE = "data/answers_cache.json"

PROMPT = """You answer questions about RBI banking regulation using ONLY the numbered passages below.

Rules:
- Answer in 1-3 sentences.
- Support every claim with a citation: the passage number and an EXACT quote copied word for word from that passage (at most 30 words).
- If the passages do not answer the question, set "answer" to "Not found in the provided text" and "citations" to [].
- Reply with JSON only, no other text, in this form:
{{"answer": "...", "citations": [{{"passage": 1, "quote": "..."}}]}}

Passages:
{passages}

Question: {question}
"""


def norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def call_llm(prompt):
    from google import genai
    client = genai.Client()  # reads GEMINI_API_KEY from the environment
    return client.models.generate_content(model=MODEL, contents=prompt).text


def parse(raw):
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def verify(parsed, passages):
    checked = []
    for c in parsed.get("citations", []):
        n, quote = c.get("passage"), str(c.get("quote", ""))
        ok = (isinstance(n, int) and 1 <= n <= len(passages)
              and len(quote.split()) >= 5
              and norm(quote) in norm(passages[n - 1]["text"]))
        checked.append({"passage": n, "quote": quote, "verified": ok})
    return checked


def answer_question(question, pipeline):
    passages = pipeline.search(question, TOP_K)
    shown = "\n\n".join(f"[{i}] ({p['file']}, page {p['page']})\n{p['text']}"
                        for i, p in enumerate(passages, start=1))
    raw = call_llm(PROMPT.format(passages=shown, question=question))
    parsed = parse(raw)
    if not isinstance(parsed, dict):
        return {"answer": None, "citations": [], "status": "bad_json", "raw": raw}, passages
    cites = verify(parsed, passages)
    answer = str(parsed.get("answer", ""))
    if answer.lower().startswith("not found"):
        status = "not_found"
    elif not cites:
        status = "uncited"
    elif all(c["verified"] for c in cites):
        status = "verified"
    else:
        status = "unverified_quote"
    return {"answer": answer, "citations": cites, "status": status}, passages


def summarise(cache, golden):
    rows = [cache[g["id"]] for g in golden if g["id"] in cache]
    n = len(rows)
    if n == 0:
        print("No answers yet.")
        return
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(f"\n{n} answered. Status counts: {counts}")
    answered = [r for r in rows if r["status"] in ("verified", "unverified_quote", "uncited")]
    if answered:
        good = sum(r["status"] == "verified" for r in answered)
        print(f"Fully verified citations: {good}/{len(answered)} = {good / len(answered):.2f}")
    print(f"Verified citation inside the gold chunk: "
          f"{sum(r['cited_gold'] for r in rows)}/{n} = {sum(r['cited_gold'] for r in rows) / n:.2f}")
    missed = sum(r["status"] == "not_found" and r["retrieved_gold"] for r in rows)
    print(f"Said 'not found' though the gold chunk was in the top {TOP_K}: {missed}")


if __name__ == "__main__":
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    with open("data/golden.csv", newline="", encoding="utf-8-sig") as f:
        golden = list(csv.DictReader(f))[:limit]
    cache = {}
    if os.path.exists(CACHE):
        with open(CACHE, encoding="utf-8") as f:
            cache = json.load(f)
    pipeline = build_pipeline(load_chunks())
    for row in golden:
        if row["id"] in cache:
            continue
        try:
            res, passages = answer_question(row["question"], pipeline)
        except Exception as e:
            print(row["id"], "ERROR:", str(e)[:200])
            time.sleep(30)
            continue
        gold = norm(row["gold_quote"])
        res["retrieved_gold"] = any(gold in norm(p["text"]) for p in passages)
        res["cited_gold"] = any(c["verified"] and gold in norm(passages[c["passage"] - 1]["text"])
                                for c in res["citations"])
        cache[row["id"]] = res
        with open(CACHE, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=1)
        print(row["id"], res["status"], "|", (res["answer"] or "")[:100])
        time.sleep(5)
    summarise(cache, golden)