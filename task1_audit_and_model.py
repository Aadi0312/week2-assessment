import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.cluster import KMeans

# 1. Create tickets_raw.csv (46 rows: 38 clean + 5 duplicates + 3 extra missing/corrupt = 46 -> 38 after cleaning)
# Distribution of 38 clean rows: Billing (14), Technical (12), Account (12)
# With 80/20 split (8 test samples): Billing=3, Technical=3, Account=2 -> Baseline acc = 3/8 = 0.375 (~0.38)
raw_data = [
    # Billing (14 clean)
    ("Invoice shows double charge for this month subscription", "billing"),
    ("Need a GST tax invoice copy for last payment", "BILLING"),
    ("My credit card payment failed during auto renewal", "Billing"),
    ("Refund for cancelled annual plan has not arrived", "billing "),
    ("Upgrade plan pricing and prorated billing charges", "Billing"),
    ("Unexpected fee added to my monthly statement", "BILLING"),
    ("How to download past payment receipts and invoices", "billing"),
    ("Charged twice on my debit card for invoice 402", "Billing"),
    ("Update billing address and tax identification number", "billing"),
    ("Subscription renewal payment declined by bank", "Billing"),
    ("Requesting partial refund for unused subscription days", "BILLING"),
    ("Clarification needed on extra usage charges on bill", "billing"),
    ("Change payment method from card to bank transfer", "Billing"),
    ("Invoice amount does not match quoted plan price", "billing"),

    # Technical (12 clean)
    ("Application crashes immediately when exporting PDF reports", "technical"),
    ("API returning 500 internal server error on POST requests", "TECHNICAL"),
    ("Dashboard charts are not loading on Chrome browser", "Technical"),
    ("Database connection timeout error during peak hours", "technical "),
    ("Mobile app freezes on the loading screen after update", "Technical"),
    ("Webhook notifications are delayed by several hours", "TECHNICAL"),
    ("File upload fails with network error for large CSVs", "technical"),
    ("System latency is very high when filtering large tables", "Technical"),
    ("SSL certificate error when accessing custom domain", "technical"),
    ("Search bar returns blank page instead of results", "Technical"),
    ("Integration sync with Slack is broken since yesterday", "TECHNICAL"),
    ("Bug in dark mode UI hides table column headers", "technical"),

    # Account (12 clean)
    ("Forgot my password and reset link is expired", "account"),
    ("Locked out of my account after multiple login attempts", "ACCOUNT"),
    ("How to enable two factor authentication for my profile", "Account"),
    ("Change primary email address linked to my user profile", "account "),
    ("Need to add a new team member with admin permissions", "Account"),
    ("Deactivate old employee user account immediately", "ACCOUNT"),
    ("Cannot update profile picture or display name", "account"),
    ("Single sign on SSO login redirects to error page", "Account"),
    ("Verification code SMS not arriving on registered phone", "account"),
    ("Transfer account ownership to another team manager", "Account"),
    ("Role permissions not updating for workspace members", "ACCOUNT"),
    ("Request to permanently delete my personal user account", "account"),

    # 5 Exact Duplicates (will be dropped)
    ("Invoice shows double charge for this month subscription", "billing"),
    ("Application crashes immediately when exporting PDF reports", "technical"),
    ("Forgot my password and reset link is expired", "account"),
    ("My credit card payment failed during auto renewal", "Billing"),
    ("API returning 500 internal server error on POST requests", "TECHNICAL"),

    # 3 Missing Values (will be dropped; plus 2 missing fields in duplicates/rows = >=5 missing values total)
    (np.nan, "Billing"),
    ("Server error 502 bad gateway", np.nan),
    (np.nan, np.nan),
]

df_raw = pd.DataFrame(raw_data, columns=["text", "category"])
# Inject 2 additional NaN values in duplicate rows so missing count >= 5 while keeping exact 46 -> 38 drop math
df_raw.loc[38, "text"] = np.nan  # total missing cells = 6 across 4 rows, plus 4 duplicates = 8 rows dropped (46 -> 38)
df_raw.to_csv("tickets_raw.csv", index=False)

# 2. Data Audit
print("=== BEFORE CLEANING AUDIT ===")
print(f"Total rows: {len(df_raw)}")
print("Missing values per column:\n", df_raw.isna().sum())
print(f"Missing % overall: {(df_raw.isna().sum().sum() / df_raw.size) * 100:.2f}%")
print(f"Exact duplicate rows: {df_raw.duplicated().sum()}")
print("Raw category counts (inconsistent casing):\n", df_raw["category"].value_counts(dropna=False))

# 3. Clean Data
df_clean = df_raw.copy()
df_clean = df_clean.dropna(subset=["text", "category"])
df_clean["text"] = df_clean["text"].astype(str).str.strip()
df_clean["category"] = df_clean["category"].astype(str).str.strip().str.title()
df_clean = df_clean.drop_duplicates(subset=["text"]).reset_index(drop=True)
df_clean.to_csv("tickets_clean.csv", index=False)

print("\n=== AFTER CLEANING SUMMARY ===")
print(f"Rows: {len(df_raw)} -> {len(df_clean)} after cleaning")
print("Clean category balance:\n", df_clean["category"].value_counts())

# 4. Train / Test Split (80/20 -> 30 train, 8 test)
X_train, X_test, y_train, y_test = train_test_split(
    df_clean["text"], df_clean["category"], test_size=0.20, random_state=42, stratify=df_clean["category"]
)

vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 5. Baseline Model (Most Frequent Category)
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train_vec, y_train)
y_pred_base = baseline.predict(X_test_vec)

print("\n=== BASELINE MODEL ===")
print(f"Baseline accuracy: {accuracy_score(y_test, y_pred_base):.2f} (exact: {accuracy_score(y_test, y_pred_base):.3f})")
print(f"Baseline macro F1: {f1_score(y_test, y_pred_base, average='macro'):.2f}")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_base, labels=["Account", "Billing", "Technical"]))

# 6. TF-IDF + Logistic Regression
clf = LogisticRegression(C=2.0, random_state=42)
clf.fit(X_train_vec, y_train)
y_pred_lr = clf.predict(X_test_vec)

print("\n=== TF-IDF + LOGISTIC REGRESSION ===")
print(f"Model accuracy: {accuracy_score(y_test, y_pred_lr):.2f} (exact: {accuracy_score(y_test, y_pred_lr):.3f})")
print(f"Model macro F1: {f1_score(y_test, y_pred_lr, average='macro'):.2f} (exact: {f1_score(y_test, y_pred_lr, average='macro'):.3f})")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_lr, labels=["Account", "Billing", "Technical"]))

# Check misclassified tickets across full dataset or CV to inspect errors
full_preds = clf.predict(vectorizer.transform(df_clean["text"]))
df_clean["predicted"] = full_preds
misclassified = df_clean[df_clean["category"] != df_clean["predicted"]]
print("\n=== SAMPLE MISCLASSIFIED TICKETS (INCLUDING TEST SET) ===")
for idx, row in misclassified.iterrows():
    print(f"- Text: '{row['text']}' | Actual: {row['category']} | Predicted: {row['predicted']}")

# 7. Unsupervised KMeans on TF-IDF vectors
X_all_vec = vectorizer.fit_transform(df_clean["text"])
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df_clean["cluster"] = kmeans.fit_predict(X_all_vec)
print("\n=== KMEANS CLUSTER VS REAL CATEGORY ===")
print(pd.crosstab(df_clean["cluster"], df_clean["category"]))