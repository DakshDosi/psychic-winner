import csv
import os

LEDGER_FILE = "ledger.csv"

def save_expense(data):

    file_exists = os.path.isfile(LEDGER_FILE)

    with open(LEDGER_FILE, "a", newline="") as f:

        writer = csv.writer(f)

        if not file_exists:
            writer.writerow(["date","item","category","amount"])

        writer.writerow([
            data["date"],
            data["item"],
            data["category"],
            data["amount"]
        ])

    print("Expense saved to ledger.")