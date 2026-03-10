

import re
import csv
import json
import dateparser

CATEGORY_KEYWORDS = {
    "food":          ["lunch", "dinner", "breakfast", "coffee", "tea", "snacks",
                      "restaurant", "food", "meal", "canteen", "takeout", "delivery",
                      "popcorn", "drink", "cake", "pakoda", "thali"],
    "transport":     ["petrol", "fuel", "cab", "uber", "ola", "auto", "bus", "metro",
                      "train", "tram", "ticket", "parking", "toll", "conveyance",
                      "ride", "fare", "flight", "airport"],
    "groceries":     ["grocery", "groceries", "vegetables", "fruits", "milk", "eggs",
                      "supermarket", "market", "cleaning", "cleaner", "cooking"],
    "utilities":     ["electricity", "water", "wifi", "broadband", "gas", "cylinder",
                      "mobile", "recharge", "internet", "bill", "prepaid", "purifier"],
    "health":        ["medicine", "medicines", "doctor", "hospital", "gym",
                      "pharmacy", "checkup", "spectacles", "protein", "eye", "health"],
    "shopping":      ["shirt", "shoes", "jacket", "clothes", "wallet", "perfume",
                      "flowers", "gloves", "gift", "headphones", "shopping", "amazon",
                      "online order", "purchased"],
    "education":     ["tuition", "school", "college", "course", "book", "books",
                      "stationery", "sheets", "newspaper", "fees", "subscription"],
    "entertainment": ["cinema", "movie", "film", "popcorn", "coaching",
                      "badminton", "game", "concert"],
    "electronics":   ["phone", "laptop", "charger", "stabilizer", "router",
                      "screen", "headphones", "printer", "electronics"],
    "rent":          ["rent", "maintenance", "plumber", "repair", "advance"],
    "personal care": ["haircut", "laundry", "manicure", "salon", "spa"],
    "office":        ["printer", "stationery", "domain", "ink", "paper", "office"],
    "insurance":     ["insurance", "premium", "policy"],
    "charity":       ["donation", "charity", "donate"],
}


def extract_amount(text: str) -> str | None:
    """Extract the first numeric amount (int or float) from text."""
    text = text.replace(",", "")
    match = re.search(r"₹?\s*(\d+(?:\.\d+)?)\s*(?:k\b)?", text, re.IGNORECASE)
    if match:
        val = float(match.group(1))
        if "k" in text[match.end()-1:match.end()+1].lower():
            val *= 1000
        return str(int(val)) if val == int(val) else str(val)
    return None


def extract_date(text: str) -> str | None:
    """Use dateparser to extract a date reference."""
    # Grab typical date phrases first
    date_phrases = re.findall(
        r"(?:yesterday|today|tomorrow|last\s+\w+|this\s+\w+|on\s+\w+|"
        r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
        r"last\s+weekend|\d{1,2}[\/\-]\d{1,2}(?:[\/\-]\d{2,4})?)",
        text, re.IGNORECASE
    )
    for phrase in date_phrases:
        parsed = dateparser.parse(phrase, settings={"PREFER_DAY_OF_MONTH": "first"})
        if parsed:
            return parsed.strftime("%Y-%m-%d")
    # Fallback: try whole text
    parsed = dateparser.parse(text, settings={"PREFER_DAY_OF_MONTH": "first"})
    return parsed.strftime("%Y-%m-%d") if parsed else None


def extract_category(text: str) -> str:
    """Match text against keyword dictionary."""
    text_lower = text.lower()
    scores = {cat: 0 for cat in CATEGORY_KEYWORDS}
    for cat, keywords in CATEGORY_KEYWORDS.items():
        for kw in keywords:
            if kw in text_lower:
                scores[cat] += 1
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "other"


def extract_item(text: str, category: str) -> str:
    """Return best-guess item using category keywords found in text."""
    text_lower = text.lower()
    for kw in CATEGORY_KEYWORDS.get(category, []):
        if kw in text_lower:
            return kw
    return category  # fallback to category name


def extract(text: str) -> dict:
    """Full extraction pipeline for one sentence."""
    amount   = extract_amount(text)
    date     = extract_date(text)
    category = extract_category(text)
    item     = extract_item(text, category)
    return {"text": text, "amount": amount, "date": date,
            "category": category, "item": item}

# ─── Batch Processing ──────────────────────────────────────────────────────────

def run_on_csv(input_csv: str, output_json: str, split: str = "all"):
    """
    Read input CSV, run extraction, save predictions as JSON.
    split: 'train' (rows 0-79), 'test' (rows 80-99), 'all'
    """
    results = []
    with open(input_csv, newline="", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))

    if split == "train":
        rows = reader[:80]
    elif split == "test":
        rows = reader[80:]
    else:
        rows = reader

    for row in rows:
        pred = extract(row["text"])
        pred["true_amount"]   = row["amount"]
        pred["true_date"]     = row["date"]
        pred["true_category"] = row["category"]
        pred["true_item"]     = row["item"]
        results.append(pred)

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[rule_model] Saved {len(results)} predictions → {output_json}")
    return results


if __name__ == "__main__":
    import sys
    csv_file = sys.argv[1] if len(sys.argv) > 1 else "expenses_dataset.csv"

    # Run on test set (last 20 rows)
    run_on_csv(csv_file, "rule_predictions_test.json", split="test")

    # Quick demo on one sentence
    demo = "spent around 250 on groceries yesterday"
    print("\nDemo extraction:")
    print(json.dumps(extract(demo), indent=2))
