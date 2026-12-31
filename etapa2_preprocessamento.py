"""Etapa 2 - Pre-processamento: ausentes, engenharia de features, escala e divisao treino/teste."""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle

df = pd.read_csv("data/transacoes_sinteticas.csv")
print("antes:", df.shape, "| ausentes:", int(df.isna().sum().sum()))

# 1) valores ausentes -> mediana da coluna
df = df.fillna(df.median(numeric_only=True))

# 2) engenharia de features a partir do tempo e do valor
df["Hora"] = (df["Time"] // 3600) % 24
df["DiaSemana"] = (df["Time"] // 86400) % 7
df["Amount_log"] = np.log1p(df["Amount"])
df["Amount_diff_media"] = df["Amount"] - df["Amount"].mean()
df = df.drop(columns=["Time", "Amount"])

X, y = df.drop(columns=["Class"]), df["Class"]
print("features finais:", list(X.columns))

# 3) divisao estratificada (mantem os 0,17% de fraude nos dois lados)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
print(f"treino: {X_tr.shape}, fraudes {int(y_tr.sum())} | teste: {X_te.shape}, fraudes {int(y_te.sum())}")

# 4) padronizacao ajustada so no treino (evita vazamento)
scaler = StandardScaler().fit(X_tr)
pd.DataFrame(scaler.transform(X_tr), columns=X.columns).to_csv("data/X_treino.csv", index=False)
pd.DataFrame(scaler.transform(X_te), columns=X.columns).to_csv("data/X_teste.csv", index=False)
y_tr.to_csv("data/y_treino.csv", index=False); y_te.to_csv("data/y_teste.csv", index=False)
with open("models/scaler.pkl", "wb") as f: pickle.dump(scaler, f)
print("ausentes depois:", int(df.isna().sum().sum()), "| arquivos salvos em data/ e models/")
