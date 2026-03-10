# from spacy_model import spacy_extract

# print("Expense NLP Demo")
# print("Type an expense sentence (or type exit)\n")

# while True:
#     text = input("Enter expense: ")

#     if text.lower() == "exit":
#         break

#     result = spacy_extract(text)

#     print("\nExtracted Information")
#     print("---------------------")
#     print("Amount:", result["amount"])
#     print("Category:", result["category"])
#     print("Date:", result["date"])
#     print("Item:", result["item"])
#     print()


import whisper
from spacy_model import spacy_extract
from collector import save_expense
from rule_model import extract

model = whisper.load_model("base")

audio = "road.wav"

result = model.transcribe(audio)

text = result["text"]

print("Speech text:", text)


result = extract(text)

save_expense(result)
print("Extracted:", result)