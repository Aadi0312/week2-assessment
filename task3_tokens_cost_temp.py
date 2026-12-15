import tiktoken
import os
# from openai import OpenAI  # Uncomment if running live API calls

# 1. Token Counting & Words-per-Token with tiktoken
enc = tiktoken.get_encoding("cl100k_base")

texts = [
    "Hello, how can I help you today?",
    "Invoice #INV-2026-8841 shows an unapplied credit of $149.50 on your enterprise subscription.",
    "def cosine_similarity(a, b): return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))",
    "Artificial intelligence governance requires strict data auditing, human-in-the-loop review, and clear evaluation metrics."
]

print("=== 1. TOKEN COUNT & WORDS PER TOKEN ===")
for i, t in enumerate(texts, 1):
    tokens = enc.encode(t)
    word_count = len(t.split())
    wpt = word_count / len(tokens)
    print(f"Text {i}: Words={word_count}, Tokens={len(tokens)}, Words/Token={wpt:.2f}")

# 2. Monthly Cost Estimation
chats_per_day = 300
days_per_month = 30
input_tokens_per_chat = 1200
output_tokens_per_chat = 300

# Example Trainer Pricing (GPT-4o-mini: $0.15 per 1M input, $0.60 per 1M output)
INPUT_PRICE_PER_1M = 0.15
OUTPUT_PRICE_PER_1M = 0.60

total_chats = chats_per_day * days_per_month  # 9,000 chats/month
total_input_tokens = total_chats * input_tokens_per_chat    # 10,800,000 tokens
total_output_tokens = total_chats * output_tokens_per_chat  # 2,700,000 tokens

monthly_input_cost = (total_input_tokens / 1_000_000) * INPUT_PRICE_PER_1M
monthly_output_cost = (total_output_tokens / 1_000_000) * OUTPUT_PRICE_PER_1M
total_monthly_cost = monthly_input_cost + monthly_output_cost

print("\n=== 2. MONTHLY COST ESTIMATE ===")
print(f"Total Monthly Chats: {total_chats:,}")
print(f"Input Tokens: {total_input_tokens:,} -> ${monthly_input_cost:.2f}")
print(f"Output Tokens: {total_output_tokens:,} -> ${monthly_output_cost:.2f}")
print(f"Total Estimated Monthly Cost: ${total_monthly_cost:.2f}")
from transformers import pipeline

llm = pipeline(
    "text-generation",
    model="HuggingFaceTB/SmolLM2-360M-Instruct",
    device_map="auto"
)

# 3. One open-ended prompt run 5 times at greedy (temp ~0) vs sampling (temp = 1.0)
prompt = "Give one short slogan for a team productivity app."

print("=== 5 RUNS: LOW/GREEDY (do_sample=False, ~temp 0) ===")
greedy_outputs = []
for run in range(1, 6):
    out = llm(
        [{"role": "user", "content": prompt}],
        max_new_tokens=30,
        do_sample=False
    )
    text = out[0]["generated_text"][-1]["content"].strip()
    greedy_outputs.append(text)
    print(f"Run {run}: {text}")

print("\n=== 5 RUNS: HIGH SAMPLING (do_sample=True, temperature=1.0) ===")
sampled_outputs = []
for run in range(1, 6):
    out = llm(
        [{"role": "user", "content": prompt}],
        max_new_tokens=30,
        do_sample=True,
        temperature=1.0
    )
    text = out[0]["generated_text"][-1]["content"].strip()
    sampled_outputs.append(text)
    print(f"Run {run}: {text}")

print(f"\nUnique responses (greedy): {len(set(greedy_outputs))}/5")
print(f"Unique responses (temp=1.0): {len(set(sampled_outputs))}/5")

# 4. Made-up fact test: without vs with "say I don't know if unsure"
fake_question = "Who won the 2023 Chennai Intergalactic Cricket Cup?"

no_guard = llm(
    [{"role": "user", "content": fake_question}],
    max_new_tokens=70,
    do_sample=False
)[0]["generated_text"][-1]["content"].strip()

with_guard = llm(
    [
        {"role": "system", "content": "Answer only if you are sure. Say 'I don't know' if unsure."},
        {"role": "user", "content": fake_question}
    ],
    max_new_tokens=70,
    do_sample=False
)[0]["generated_text"][-1]["content"].strip()

print("\n=== MADE-UP FACT TEST ===")
print("Without 'I don't know':", no_guard)
print("With 'I don't know'   :", with_guard)