"""
spacy_model.py
spaCy Baseline Expense Extractor
Uses en_core_web_sm for MONEY / DATE NER, keyword dict for category.

Requirements:
    pip install spacy
    python -m spacy download en_core_web_sm
"""

import csv
import json
import re
import dateparser
import spacy
#i spent 10,000 on food today

# Load pretrained model
nlp = spacy.load("en_core_web_sm")

# ─── Same category dictionary as rule_model ────────────────────────────────────
CATEGORY_KEYWORDS = {
    "food":          ["lunch", "dinner", "breakfast", "coffee", "tea", "snacks",
                      "restaurant", "food", "meal", "canteen", "takeout", "delivery",
                      "popcorn", "drink", "cake", "pakoda"],
    "transport":     ["petrol", "fuel", "cab", "uber", "ola", "auto", "bus", "metro",
                      "train", "tram", "ticket", "parking", "toll", "conveyance",
                      "ride", "fare", "flight", "airport"],
    "groceries":     ["grocery", "groceries", "vegetables", "fruits", "milk", "eggs",
                      "supermarket", "market", "cleaning", "cooking"],
    "utilities":     ["electricity", "water", "wifi", "broadband", "gas", "cylinder",
                      "mobile", "recharge", "internet", "bill", "prepaid"],
    "health":        ["medicine", "medicines", "doctor", "hospital", "gym",
                      "pharmacy", "checkup", "spectacles", "protein", "eye"],
    "shopping":      ["shirt", "shoes", "jacket", "clothes", "wallet", "perfume",
                      "flowers", "gloves", "gift", "headphones", "shopping"],
    "education":     ["tuition", "school", "college", "course", "book", "books",
                      "stationery", "sheets", "newspaper", "fees"],
    "entertainment": ["cinema", "movie", "film", "coaching", "badminton", "game"],
    "electronics":   ["phone", "laptop", "charger", "stabilizer", "router",
                      "screen", "printer"],
    "rent":          ["rent", "maintenance", "plumber", "repair", "advance"],
    "personal care": ["haircut", "laundry", "manicure", "salon", "spa"],
    "office":        ["printer", "stationery", "domain", "ink", "paper", "office"],
    "insurance":     ["insurance", "premium", "policy"],
    "charity":       ["donation", "charity", "donate"],
}

def spacy_extract_amount(doc):
    # first try spaCy MONEY entity
    for ent in doc.ents:
        if ent.label_ == "MONEY":
            nums = re.findall(r"\d+(?:\.\d+)?", ent.text)
            if nums:
                return nums[0]

    # fallback regex
    text = doc.text.replace(",", "")
    match = re.search(r"(₹?\s*\d+(?:\.\d+)?\s*k?)", text.lower())

    if match:
        val = match.group(1)

        # convert 5k → 5000
        if "k" in val:
            return str(int(float(re.findall(r"\d+", val)[0]) * 1000))

        return re.findall(r"\d+", val)[0]

    return None


DATE_KEYWORDS = [
"today","yesterday","tomorrow",
"this morning","this afternoon","this evening",
"monday","tuesday","wednesday","thursday","friday","saturday","sunday",
"last week","this week","last weekend","this month"
]


def spacy_extract_date(doc):

    for ent in doc.ents:
        if ent.label_ == "DATE":

            text = ent.text.lower().strip()

            if re.fullmatch(r"\d+[k]?", text):
                continue

            parsed = dateparser.parse(text)

            if parsed:
                return parsed.strftime("%Y-%m-%d")

    # fallback search
    text = doc.text.lower()

    parsed = dateparser.parse(text)

    if parsed:
        return parsed.strftime("%Y-%m-%d")

    return None

def extract_category(text: str) -> str:
    text_lower = text.lower()
    scores = {cat: 0 for cat in CATEGORY_KEYWORDS}
    for cat, keywords in CATEGORY_KEYWORDS.items():
        for kw in keywords:
            if kw in text_lower:
                scores[cat] += 1
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "other"


def extract_item(text, category):
    text_lower = text.lower()

    for kw in CATEGORY_KEYWORDS.get(category, []):
        if kw in text_lower:
            return kw

    # fallback: first noun-like word
    words = text_lower.split()

    ignore = ["spent","paid","bought","for","on","today","yesterday"]

    for w in words:
        if w not in ignore and not w.isdigit():
            return w

    return category

def spacy_extract(text: str) -> dict:
    doc = nlp(text)
    amount   = spacy_extract_amount(doc)
    date     = spacy_extract_date(doc)
    category = extract_category(text)
    item     = extract_item(text, category)
    return {"text": text, "amount": amount, "date": date,
            "category": category, "item": item}


def run_on_csv(input_csv: str, output_json: str, split: str = "test"):
    results = []
    with open(input_csv, newline="", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))

    rows = reader[80:] if split == "test" else reader[:80] if split == "train" else reader

    for row in rows:
        pred = spacy_extract(row["text"])
        pred["true_amount"]   = row["amount"]
        pred["true_date"]     = row["date"]
        pred["true_category"] = row["category"]
        pred["true_item"]     = row["item"]
        results.append(pred)

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[spacy_model] Saved {len(results)} predictions → {output_json}")
    return results


if __name__ == "__main__":
    import sys
    csv_file = sys.argv[1] if len(sys.argv) > 1 else "expenses_dataset.csv"
    run_on_csv(csv_file, "spacy_predictions_test.json", split="test")

    demo = "spent around 250 on groceries yesterday"
    print("\nDemo extraction:")
    print(json.dumps(spacy_extract(demo), indent=2))
