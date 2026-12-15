import numpy as np
from sentence_transformers import SentenceTransformer

# 1. 12 FAQ Questions (HR, IT, Payroll)
faqs = [
    # HR (4)
    {"dept": "HR", "q": "What is the company policy on remote work and hybrid office days?", "a": "Employees may work remotely up to 3 days a week with manager approval."},
    {"dept": "HR", "q": "How many annual paid leaves and sick days am I entitled to?", "a": "You receive 18 days of annual leave and 10 days of sick leave per calendar year."},
    {"dept": "HR", "q": "What is the process for submitting a resignation and notice period?", "a": "Submit resignation on the HR portal; standard notice period is 60 days."},
    {"dept": "HR", "q": "How do I claim health insurance reimbursement for dependents?", "a": "Upload hospital bills on the insurance portal within 30 days of discharge."},

    # IT (4)
    {"dept": "IT", "q": "How do I reset my forgotten active directory or SSO password?", "a": "Visit id.company.com and click 'Forgot Password' to reset via OTP."},
    {"dept": "IT", "q": "How to configure VPN access on a personal or company laptop?", "a": "Install GlobalProtect VPN and authenticate using your corporate email."},
    {"dept": "IT", "q": "Who do I contact if my laptop screen is damaged or hardware fails?", "a": "Raise a hardware replacement ticket on the IT ServiceDesk portal."},
    {"dept": "IT", "q": "How do I request software installation permissions on Windows?", "a": "Submit an admin-elevation request with your manager's approval."},

    # Payroll (4)
    {"dept": "Payroll", "q": "On which date of the month are employee wages disbursed?", "a": "Monthly pay is deposited on the last working day of every month."},
    {"dept": "Payroll", "q": "Where can I download my monthly payslip and Form 16 tax statement?", "a": "Log into the Payroll portal under 'Tax & Payslips' to download PDFs."},
    {"dept": "Payroll", "q": "How do I update my bank account details for direct deposit?", "a": "Submit a cancelled cheque in the Payroll portal before the 15th of the month."},
    {"dept": "Payroll", "q": "How are overtime hours and weekend shift allowances calculated?", "a": "Approved overtime is paid at 1.5x hourly rate in the following pay cycle."}
]

# 2. Embed FAQs using sentence-transformers
model = SentenceTransformer("all-MiniLM-L6-v2")
faq_texts = [item["q"] for item in faqs]
faq_embeddings = model.encode(faq_texts)

# 3. Manual Cosine Similarity with NumPy
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot_product / (norm_a * norm_b))

# 4. Semantic Search & Keyword Search
def semantic_search(query: str, top_k: int = 3):
    q_emb = model.encode([query])[0]
    scored = []
    for idx, emb in enumerate(faq_embeddings):
        score = cosine_similarity(q_emb, emb)
        scored.append((score, faqs[idx]["dept"], faqs[idx]["q"]))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]

def keyword_search(query: str, top_k: int = 3):
    stop = {"i", "is", "the", "a", "to", "from", "on", "in", "for", "of", "and"}
    q_words = set(query.lower().split()) - stop
    scored = []
    for item in faqs:
        doc_words = set(item["q"].lower().replace("?", "").split()) - stop
        overlap = len(q_words.intersection(doc_words))
        scored.append((overlap, item["dept"], item["q"]))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [s for s in scored if s[0] > 0][:top_k]

# 5. Test Queries
queries = ["I cannot log in", "when is salary credited", "work from home rules"]

for q in queries:
    print(f"\nQuery: '{q}'")
    kw_res = keyword_search(q)
    sem_res = semantic_search(q, top_k=3)
    print("  Keyword Top-1 :", kw_res[0] if kw_res else "No match found")
    print("  Semantic Top-1:", (round(sem_res[0][0], 3), sem_res[0][1], sem_res[0][2]))