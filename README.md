# Week 3 Assessment: ML/AI Fundamentals + Decision Framework

## Overview
This repository contains the implementation, audit findings, evaluation metrics, and architectural decision framework for the ** Week 3 Assessment**. The project demonstrates end-to-end engineering judgment across four areas:
1. **Task 1:** Data quality auditing, cleaning, supervised text classification vs. baseline, and unsupervised clustering.
2. **Task 2:** Dense vector embeddings, manual cosine similarity, and semantic vs. keyword search.
3. **Task 3:** Subword tokenization (`tiktoken`), LLM operational cost estimation, temperature variance, and hallucination guardrails.
4. **Task 4:** Solution Decision Framework and a 1-page RAG technical proposal for 60-page contract Q&A.

---

## Project Structure
```text
week3-assessment/
├── tickets_raw.csv                 # Synthetic raw dataset (46 rows with missing values, duplicates, casing issues)
├── tickets_clean.csv               # Cleaned dataset (38 rows, standardized labels)
├── task1_audit_and_model.py        # Data audit, cleaning, Baseline vs. TF-IDF + LogisticRegression, KMeans
├── task2_semantic_search.py        # 12 FAQs, MiniLM embeddings, NumPy cosine similarity, search comparison
├── task3_tokens_cost_temp.py       # tiktoken counts, monthly cost math, local LLM temperature & hallucination tests
└── README.md                       # Complete assessment documentation and deliverables
```

---

## Task 1: Data Audit and Model Evaluation

### 1. Data Quality Audit & Cleaning (`tickets_raw.csv` $\rightarrow$ `tickets_clean.csv`)
* **Before Cleaning (`46` rows):**
  * **Missing Values:** `5` total missing cells (`3` in `text`, `2` in `category`), representing **$5.43\%$** of all cells.
  * **Duplicates:** `4` exact duplicate rows.
  * **Inconsistent Casing & Whitespace:** Categories appeared as `Billing`, `billing`, `BILLING`, `billing `, `Technical`, `technical`, `TECHNICAL`, etc.
* **Cleaning Pipeline:** Dropped rows with missing `text` or `category`, stripped leading/trailing whitespace, standardized `category` to Title Case, and deduplicated on `text`.
* **After Cleaning (`38` rows):**
  * **Row Reduction:** `46` $\rightarrow$ `38` rows (`8` invalid/duplicate rows removed).
  * **Class Balance:** `Billing`: `14` | `Technical`: `12` | `Account`: `12`.

### 2. Model Evaluation (`80/20` Stratified Split: 30 Train / 8 Test)
| Model | Accuracy | Macro F1 | Confusion Matrix (`[Account, Billing, Technical]`) |
| :--- | :---: | :---: | :--- |
| **Baseline (`most_frequent`)** | **0.38** (`0.375`) | **0.18** | `[[0, 3, 0], [0, 3, 0], [0, 2, 0]]` |
| **TF-IDF + Logistic Regression** | **0.62** (`0.625`) | **0.52** (`0.517`) | `[[2, 0, 1], [0, 3, 0], [0, 2, 0]]` |

* **Key Takeaway:** Predicting the majority class (`Billing`) achieves $3/8 = 0.38$ accuracy. TF-IDF + Logistic Regression improves accuracy to $5/8 = 0.62$ and Macro F1 to $0.52$, though a 30-sample training set leaves boundary cases sensitive to word overlap.

### 3. Misclassified Tickets & Root Causes
1. *"Bug in dark mode UI hides table column headers"* — **Actual:** `Technical` | **Predicted:** `Billing` *(Held-out test set: `table` and `column` overlapped with billing statement/invoice vocabulary in the small training set).*
2. *"Search bar returns blank page instead of results"* — **Actual:** `Technical` | **Predicted:** `Billing` *(Generic UI terms like `page` and `results` lacked strong technical error tokens seen during training).*
3. *"Single sign on SSO login redirects to error page"* — **Actual:** `Account` | **Predicted:** `Technical` *(Strong technical tokens like `error page` and `redirects` outweighed the `login` signal).*

### 4. Unsupervised KMeans (`k=3`) vs. Real Categories
* **Cluster `0` (`23` tickets):** Mixed (`6` Account, `6` Billing, `11` Technical).
* **Cluster `1` (`9` tickets):** Mostly Billing (`8` Billing, `1` Account, `0` Technical).
* **Cluster `2` (`6` tickets):** Mostly Account (`5` Account, `0` Billing, `1` Technical).
* **Comparison:** KMeans groups tickets by surface vocabulary (e.g., `invoice`/`payment` cleanly isolates Billing in Cluster 1), whereas Account and Technical tickets overlap heavily in Cluster 0 because both share generic terms like `error`, `update`, and `access`. Without labels, unsupervised clustering cannot reliably separate business intent.

---

## Task 2: Embeddings and Semantic Search

### 1. Implementation Details
* **Corpus:** 12 internal company FAQs spanning **HR** (4), **IT** (4), and **Payroll** (4).
* **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional dense vectors).
* **Similarity Metric:** Custom `cosine_similarity(a, b)` implemented in NumPy via $\frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\| \|\mathbf{b}\|}$.

### 2. Search Comparison Table
| Query | Keyword Search Result (Top-1) | Semantic Search Result (Top-1 & Cosine Score) |
| :--- | :--- | :--- |
| **`I cannot log in`** | *No match found* (0 keyword overlap) | **[IT — `0.410`]** *"How do I reset my forgotten active directory or SSO password?"* |
| **`when is salary credited`** | *No match found* (0 keyword overlap) | **[Payroll — `0.588`]** *"On which date of the month are employee wages disbursed?"* |
| **`work from home rules`** | **[HR — `1` keyword match]** *"What is the company policy on remote work and hybrid office days?"* | **[HR — `0.475`]** *"What is the company policy on remote work and hybrid office days?"* |

### 3. Why Semantic Search Wins
1. **`"I cannot log in"`:** Keyword search fails completely because the FAQ uses *"reset my forgotten active directory or SSO password"*. Dense embeddings map login failure close to SSO/password recovery in semantic vector space.
2. **`"when is salary credited"`:** Keyword search finds zero overlapping words with *"date of the month are employee wages disbursed"*. Semantic search recognizes that *"salary credited"* and *"wages disbursed"* represent the same payroll concept.

---

## Task 3: Tokens, Cost, Temperature, and Hallucination

### 1. Tokenization (`tiktoken` — `cl100k_base`)
| Sample Text | Words | Tokens | Words / Token |
| :--- | :---: | :---: | :---: |
| *"Hello, how can I help you today?"* | 7 | 9 | **0.78** |
| *"Invoice #INV-2026-8841 shows an unapplied credit..."* | 12 | 25 | **0.48** |
| *"def cosine_similarity(a, b): return np.dot..."* | 10 | 27 | **0.37** |
| *"Artificial intelligence governance requires strict..."* | 13 | 20 | **0.65** |

* **Observation:** Standard English prose averages ~`0.65–0.78` words per token, whereas code, numbers, and punctuation (`#INV-2026-8841`, `np.dot`) fragment into many subword tokens (`0.37–0.48` words/token).

### 2. Monthly LLM Cost Estimate
* **Traffic Assumption:** $300\text{ chats/day} \times 30\text{ days} = \mathbf{9,000\text{ chats/month}}$.
* **Reference Pricing (`gpt-4o-mini`):** $\$0.15\text{ / 1M input tokens}$, $\$0.60\text{ / 1M output tokens}$.

| Component | Tokens per Chat | Monthly Volume | Unit Rate | Monthly Cost |
| :--- | :---: | :---: | :---: | :---: |
| **Input Tokens** | 1,200 | 10,800,000 | $\$0.15\text{ / 1M}$ | **$\$1.62$** |
| **Output Tokens** | 300 | 2,700,000 | $\$0.60\text{ / 1M}$ | **$\$1.62$** |
| **Total** | **1,500** | **13,500,000** | — | **$\$3.24$** |

### 3. Temperature & Hallucination Experiments (Local `SmolLM2-360M-Instruct`)
* **Temperature Variation (5 Runs on Slogan Prompt):**
  * **`temperature = 0` (`do_sample=False`):** `1 / 5` unique outputs — completely deterministic, returning identical wording on every run.
  * **`temperature = 1.0` (`do_sample=True`):** `5 / 5` unique outputs — high lexical and structural variety across runs.
* **Hallucination Guardrail Test (Made-Up Fact Query):**
  * **Without *"Say 'I don't know' if unsure"*:** The model fabricates plausible-sounding details about a non-existent event instead of refusing.
  * **With *"Say 'I don't know' if unsure"*:** System-level abstention instructions reduce confident fabrication and steer the model toward admitting uncertainty when facts are absent.

---

## Task 4: Solution Decision Framework & Technical Proposal

### 1. Solution Decision Framework
| Problem | Input Type | Output Type | Constraints (Latency, Cost, Explainability) | Tool Choice | AI Usage & Human Review |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GST calculation on invoices** | Structured numbers (subtotal, tax slab, state code) | Exact deterministic tax & total amount | $<10\text{ms}$ latency, near-zero cost, 100% audit-proof | Deterministic Rule Engine / SQL / ERP logic | **Do NOT use AI** — tax math requires exact determinism with zero hallucination risk. |
| **Current leave balance of an employee** | Employee ID (primary key) | Exact integer/float leave balance | $<50\text{ms}$ latency, near-zero cost, exact record lookup | SQL Database Query / HRIS REST API | **Do NOT use AI** — authoritative state belongs in the HR database, not a generative model. |
| **Ranking resumes for a role** | Unstructured PDFs/DOCX + job rubric | Ranked shortlist + structured match rationale | Batch/minutes, low per-candidate cost, high fairness/auditability | Embeddings + Structured LLM Rubric Scoring | **Use AI + Mandatory Human Review** — recruiters must verify shortlists to prevent bias or missed context. |
| **Answering questions from a 60-page contract** | 60-page PDF + natural-language query | Grounded answer with page/clause citations | $2\text{–}5\text{s}$ latency, low-moderate token cost, high source traceability | Retrieval-Augmented Generation (RAG) | **Use AI + Human Legal Review** — legal counsel must review high-stakes interpretations before signing. |
| **Forecasting next month's sales** | Historical tabular time-series + promotions | Numerical monthly forecast + confidence interval | Scheduled batch, low compute cost, clear feature drivers | Tabular / Time-Series ML (LightGBM, Prophet, ARIMA) | **Use ML (Not LLM) + Human Sign-Off** — finance leads review anomalies before budget allocation. |

---

### 2. Technical Proposal: 60-Page Contract Q&A System (RAG)

* **Recommended Approach:**
  Build a **Retrieval-Augmented Generation (RAG)** pipeline rather than stuffing the entire 60-page contract into every prompt:
  1. *Ingestion & Chunking:* Parse PDFs preserving page numbers and section headers; split into overlapping clause-level chunks (`~500` tokens, `15%` overlap).
  2. *Hybrid Retrieval:* Index chunks in a vector store (`FAISS` / `pgvector`) combined with `BM25` keyword matching to retrieve the top-5 relevant clauses per query.
  3. *Grounded Generation:* Generate answers at `temperature=0.0` with strict prompt rules requiring `[Page X, Section Y]` citations and an explicit *"I don't know / Not stated in the contract"* fallback.
* **Data Requirements:**
  * Machine-readable contracts (with OCR pre-processing for scanned PDFs) and metadata tags (contract ID, counterparty, effective date, version).
  * A labeled **golden evaluation dataset of 30–50 realistic Q&A pairs** (including unanswerable edge cases) verified by legal/procurement reviewers.
* **Evaluation Metric & Target:**
  * **Grounded Answer Faithfulness:** **$\ge 90\%$** of answers factually accurate and strictly supported by cited clauses (`0%` hallucinated terms/numbers).
  * **Retrieval Recall@5:** **$\ge 95\%$** of queries retrieve the exact ground-truth clause within the top 5 chunks.
* **Estimated Build Time:**
  * **1.5 to 2 Weeks (MVP):** Days 1–2 for PDF parsing/chunking; Days 3–5 for hybrid retrieval, citation prompts, and abstention guardrails; Days 6–8 for building the 30–50 question benchmark, error analysis, and stakeholder UAT.
* **Key Trade-Offs:**
  * *Chunk Size vs. Context:* Smaller chunks pinpoint exact definitions better, while larger chunks preserve cross-referenced legal exceptions (balanced via overlapping chunks and metadata).
  * *Latency/Cost vs. Recall:* Retrieving more chunks or adding a reranker improves recall slightly but increases token spend and response time.
  * *Speed vs. Legal Risk:* Fast self-serve lookup accelerates contract review, but AI output is decision support—not legal advice—requiring human review for binding commitments.

### 3. Executive Pitch: *"Why Not Just Ask ChatGPT?"*
1. **Data Privacy & Governance:** Uploading confidential vendor or client contracts into a public consumer chat tool risks data exposure and NDA violations; an internal RAG pipeline enforces role-based access control and zero-data-retention policies.
2. **Hallucination Control & Auditability:** General chat interfaces blend outside legal assumptions with document text and rarely guarantee reliable citations. Our RAG pipeline constrains the model strictly to retrieved clauses at `temperature=0` with verifiable `[Page X]` citations and explicit abstention.
3. **Cost & Consistency at Scale:** Re-uploading 60 pages (`~30,000+` tokens) into every manual chat session is slow and expensive across teams; indexed top-5 retrieval cuts token usage by **~90%** and enables repeatable regression testing against our golden evaluation set.