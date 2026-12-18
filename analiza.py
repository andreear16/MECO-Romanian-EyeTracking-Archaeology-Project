import re
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from wordfreq import zipf_frequency
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

def parse_meco_file(filepath, lang_label):
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()
    
    blocks = re.split(r'\n(?=Text(?:ul)?\s+\d+:)', content.strip())
    records = []
    
    for block in blocks:
        lines = block.strip().splitlines()
        title = lines[0].strip()
        body_lines = []
        for line in lines[1:]:
            if re.match(r'^(Questions|Întrebări|Intrebari)\s*:', line.strip()):
                break
            if line.strip():
                body_lines.append(line.strip())
        
        text = " ".join(body_lines)
        words = re.findall(r'\b\w+\b', text.lower())
        sentences = [s for s in re.split(r'[.!?]+', text) if s.strip()]
        
        avg_word_len = np.mean([len(w) for w in words]) if words else 0
        avg_zipf = np.mean([zipf_frequency(w, lang_label) for w in words]) if words else 0
        
        records.append({
            "id": title.split(":")[0],
            "title": title,
            "lang": lang_label,
            "n_words": len(words),
            "n_sentences": len(sentences),
            "avg_sentence_len": len(words) / len(sentences) if sentences else 0,
            "avg_word_len": avg_word_len,
            "avg_zipf_freq": avg_zipf
        })
    return pd.DataFrame(records)

df_en = parse_meco_file("texte_engleza.txt", "en")
df_ro = parse_meco_file("texte_romana.txt", "ro")

fig, ax = plt.subplots(figsize=(10, 4.5))
x = np.arange(len(df_en))
width = 0.38
ax.bar(x - width/2, df_en["n_words"], width, label="Engleza (Original MECO)", color="#4C72B0")
ax.bar(x + width/2, df_ro["n_words"], width, label="Romana (Traducere)", color="#DD8452")
ax.set_ylabel("Numar de cuvinte")
ax.set_title("Comparatie lungime texte MECO: Original (EN) vs. Traducere (RO)")
ax.set_xticks(x)
ax.set_xticklabels([f"T{i+1}" for i in range(len(df_en))])
ax.legend()
plt.tight_layout()
plt.savefig("eda_texts_comparison.png", dpi=300)
plt.close()

print("=== INCARCARE DATE PUBLICE EYE-TRACKING (PROVO CORPUS LOCAL) ===")
csv_files = glob.glob("*Provo*.csv")
if not csv_files:
    raise FileNotFoundError("Nu am gasit fisierul CSV Provo in folderul D:\\arheologie!")

df_et = pd.read_csv(csv_files[0], encoding="latin1")

df_et = df_et[["Word", "Word_Number", "IA_DWELL_TIME"]].dropna()
df_et = df_et[df_et["IA_DWELL_TIME"] > 0]
df_et["Word"] = df_et["Word"].astype(str).str.strip()
df_et = df_et[df_et["Word"].str.len() > 0]

df_et["word_len"] = df_et["Word"].str.len()
df_et["zipf_freq"] = df_et["Word"].str.lower().apply(lambda w: zipf_frequency(w, "en"))
df_et["is_upper"] = df_et["Word"].str[0].str.isupper().astype(int)

print(f"Total observatii valide de eye-tracking incarcate: {len(df_et)}")

X = df_et[["word_len", "zipf_freq", "is_upper", "Word_Number"]]
y = df_et["IA_DWELL_TIME"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "1. Baseline (Mean)": DummyRegressor(strategy="mean"),
    "2. Ridge Regression": Ridge(alpha=1.0),
    "3. Random Forest": RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42),
    "4. Gradient Boosting": GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=42)
}

results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = root_mean_squared_error(y_test, preds)
    results.append({"Model": name, "MAE (ms)": round(mae, 2), "RMSE (ms)": round(rmse, 2)})

df_results = pd.DataFrame(results)
print("\n=== REZULTATE COMPARATIE MODELE (PREDICTIE TIMP CITIRE - PROVO CORPUS) ===")
print(df_results.to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 4.2))
x_m = np.arange(len(df_results))
ax.bar(x_m - 0.18, df_results["MAE (ms)"], 0.35, label="MAE (ms)", color="#55A868")
ax.bar(x_m + 0.18, df_results["RMSE (ms)"], 0.35, label="RMSE (ms)", color="#C44E52")
ax.set_ylabel("Eroare (milisecunde)")
ax.set_title("Performanta modelelor de predictie a duratei de citire (Provo Corpus)")
ax.set_xticks(x_m)
ax.set_xticklabels(df_results["Model"], rotation=15)
ax.legend()
plt.tight_layout()
plt.savefig("models_comparison.png", dpi=300)
plt.close()

print("\nGata! Imaginile 'eda_texts_comparison.png' si 'models_comparison.png' au fost salvate in folder.")