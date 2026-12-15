import os
import re
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
RAW_DATA_PATH = os.path.join(RAW_DIR, "toxicity_dataset.csv")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

if not os.path.exists(RAW_DATA_PATH):
    print("Descargando dataset público de lenguaje ofensivo...")
    url = "https://raw.githubusercontent.com/t-davidson/hate-speech-and-offensive-language/master/data/labeled_data.csv"
    df_descarga = pd.read_csv(url)
    df_descarga["label"] = df_descarga["class"].apply(lambda c: 1 if c in [0, 1] else 0)
    df_descarga = df_descarga.rename(columns={"tweet": "text"})[["text", "label"]]
    df_descarga.to_csv(RAW_DATA_PATH, index=False)
    print(f"[OK] Dataset original guardado en: {RAW_DATA_PATH}")

df = pd.read_csv(RAW_DATA_PATH)
print(f"Dimensiones originales: {df.shape}")

df = df.dropna(subset=["text", "label"]).copy()
df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"\brt\b", " ", text)
    text = re.sub(r"[^a-záéíóúüñ0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["text"].apply(clean_text)
df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)

clean_csv_path = os.path.join(PROCESSED_DIR, "dataset_limpio.csv")
df[["clean_text", "label"]].to_csv(clean_csv_path, index=False)
print(f"[OK] Dataset limpio guardado en: {clean_csv_path} ({len(df)} registros)")

X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"],
    df["label"],
    test_size=0.20,
    random_state=42,
    stratify=df["label"]
)

pd.DataFrame({"clean_text": X_train, "label": y_train}).to_csv(
    os.path.join(PROCESSED_DIR, "train.csv"), index=False
)
pd.DataFrame({"clean_text": X_test, "label": y_test}).to_csv(
    os.path.join(PROCESSED_DIR, "test.csv"), index=False
)
print(f"Entrenamiento: {len(X_train)} registros | Prueba: {len(X_test)} registros")

tfidf = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), max_features=10000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)
print(f"Matriz TF-IDF entrenamiento: {X_train_tfidf.shape}")
print(f"Matriz TF-IDF prueba:        {X_test_tfidf.shape}")