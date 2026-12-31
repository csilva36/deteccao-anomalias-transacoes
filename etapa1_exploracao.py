"""Etapa 1 - Analise exploratoria com dados sinteticos de transacoes.
Gera dados no formato do dataset Credit Card Fraud (Time, V1..V10, Amount, Class),
com ~0,17% de fraudes, e resume o que encontramos.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification

rng = np.random.default_rng(42)
N = 60000
X, y = make_classification(n_samples=N, n_features=10, n_informative=6,
                           n_redundant=2, weights=[0.9983, 0.0017],
                           flip_y=0.0, class_sep=1.2, random_state=42)
df = pd.DataFrame(X, columns=[f"V{i}" for i in range(1, 11)])
df["Time"] = np.sort(rng.integers(0, 172800, N))          # segundos em 2 dias
df["Amount"] = np.round(rng.lognormal(3.2, 1.1, N), 2)    # valor da transacao
df.loc[y == 1, "Amount"] *= 2.5                            # fraude tende a valor maior
df["Class"] = y
df = df[["Time"] + [f"V{i}" for i in range(1, 11)] + ["Amount", "Class"]]
# alguns valores ausentes para tratar na etapa 2
df.loc[rng.random(N) < 0.002, "V3"] = np.nan
df.to_csv("data/transacoes_sinteticas.csv", index=False)
df.head(1000).to_csv("data/amostra.csv", index=False)

print("dimensoes:", df.shape)
print("tipos:\n", df.dtypes.value_counts().to_string())
print("ausentes por coluna:\n", df.isna().sum()[df.isna().sum() > 0].to_string())
print("\nclasses:\n", df["Class"].value_counts().to_string())
print("fraude %:", round(df["Class"].mean() * 100, 3))
print("\nAmount por classe:\n", df.groupby("Class")["Amount"].describe()[["mean", "50%", "max"]].round(2).to_string())
print("\nmedia das features por classe (top diferencas):")
diff = (df.groupby("Class").mean().T[1] - df.groupby("Class").mean().T[0]).abs().sort_values(ascending=False)
print(diff.head(5).round(3).to_string())

fig, ax = plt.subplots(figsize=(6, 4))
df["Class"].value_counts().sort_index().plot(kind="bar", ax=ax, color=["#4C72B0", "#C44E52"])
ax.set_xticklabels(["Normal (0)", "Fraude (1)"], rotation=0)
ax.set_ylabel("transacoes"); ax.set_title("Distribuicao das classes")
plt.tight_layout(); plt.savefig("images/distribuicao_classes.png", dpi=120)
print("\ngrafico salvo em images/distribuicao_classes.png")
