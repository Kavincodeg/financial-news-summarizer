from transformers import pipeline

summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

text = """
The stock market experienced volatility today due to rising inflation concerns.
Investors are worried about interest rate hikes by central banks.
However, some sectors showed growth due to strong earnings reports.
"""

summary = summarizer(text, max_length=30, min_length=10, do_sample=False)

print("\nOriginal Text:\n", text)
print("\nSummary:\n", summary[0]['summary_text'])