import pandas as pd

df = pd.read_csv("ledger.csv")

summary = df.groupby("category")["amount"].sum()

print("\n===== MONTHLY EXPENSE SUMMARY =====\n")

for category, amount in summary.items():
    print(f"{category:15} ₹{amount}")

print("\n-----------------------------")
print("Total Spent: ₹", df["amount"].sum())