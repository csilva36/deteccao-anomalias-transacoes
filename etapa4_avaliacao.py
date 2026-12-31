"""Etapa 4 - Avaliacao: matriz de confusao, Precision, Recall, F1, AUC-ROC e AUC-PR."""
import pandas as pd, pickle
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score)

X_te = pd.read_csv("data/X_teste.csv"); y_te = pd.read_csv("data/y_teste.csv")["Class"]
linhas = []
for nome, arq in [("Isolation Forest", "isolation_forest"), ("LOF", "lof")]:
    modelo = pickle.load(open(f"models/{arq}.pkl", "rb"))
    pred = (modelo.predict(X_te) == -1).astype(int)
    score = pd.read_csv(f"data/scores_{arq}.csv")["score"]
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    linhas.append(dict(modelo=nome, TP=tp, FP=fp, FN=fn, TN=tn,
        Precision=round(precision_score(y_te, pred, zero_division=0), 3),
        Recall=round(recall_score(y_te, pred), 3),
        F1=round(f1_score(y_te, pred), 3),
        AUC_ROC=round(roc_auc_score(y_te, score), 3),
        AUC_PR=round(average_precision_score(y_te, score), 3)))
    print(f"{nome}: pegou {tp} das {tp+fn} fraudes, alarmes falsos {fp}")
res = pd.DataFrame(linhas); res.to_csv("data/metricas.csv", index=False)
print(res.to_string(index=False))

# Ajuste de limiar (dica da pagina do projeto): varrer thresholds no score e ficar com o melhor F1
import numpy as np
for nome, arq in [("Isolation Forest", "isolation_forest"), ("LOF", "lof")]:
    score = pd.read_csv(f"data/scores_{arq}.csv")["score"]
    melhor = max(((f1_score(y_te, (score >= t).astype(int)), t) for t in np.quantile(score, np.linspace(0.99, 0.9999, 200))))
    pred = (score >= melhor[1]).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    print(f"{nome} com limiar ajustado: F1={melhor[0]:.3f}, pegou {tp}/{tp+fn} fraudes, alarmes falsos {fp}, "
          f"Precision={precision_score(y_te,pred,zero_division=0):.3f}, Recall={recall_score(y_te,pred):.3f}")
