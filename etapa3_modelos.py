"""Etapa 3 - Modelos de deteccao de anomalias: Isolation Forest e LOF.
Ambos sao nao supervisionados: aprendem o padrao normal e apontam o que foge dele.
contamination = proporcao esperada de anomalias (0,17% de fraude)."""
import pandas as pd, pickle
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

X_tr = pd.read_csv("data/X_treino.csv"); X_te = pd.read_csv("data/X_teste.csv")
cont = 0.0017

iso = IsolationForest(n_estimators=200, contamination=cont, random_state=42, n_jobs=-1).fit(X_tr)
lof = LocalOutlierFactor(n_neighbors=20, contamination=cont, novelty=True).fit(X_tr)

for nome, modelo in [("Isolation Forest", iso), ("LOF", lof)]:
    pred = (modelo.predict(X_te) == -1).astype(int)   # -1 = anomalia
    print(f"{nome}: anomalias apontadas no teste = {pred.sum()} de {len(X_te)}")
    with open(f"models/{nome.lower().replace(' ', '_')}.pkl", "wb") as f: pickle.dump(modelo, f)
    pd.Series(-modelo.decision_function(X_te), name="score").to_csv(
        f"data/scores_{nome.lower().replace(' ', '_')}.csv", index=False)
print("modelos salvos em models/, scores em data/")
