"""Etapa 5 - Visualizacoes: dispersao PCA, curvas ROC e Precision-Recall."""
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score

X_te = pd.read_csv("data/X_teste.csv"); y_te = pd.read_csv("data/y_teste.csv")["Class"]

# 1) dispersao PCA (14 variaveis -> 2 eixos)
pca = PCA(n_components=2, random_state=42).fit(X_te)
xy = pca.transform(X_te)
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(xy[y_te == 0, 0], xy[y_te == 0, 1], s=4, alpha=0.25, label="Normal")
ax.scatter(xy[y_te == 1, 0], xy[y_te == 1, 1], s=45, color="#C44E52", label="Fraude")
ax.set_xlabel("Componente principal 1"); ax.set_ylabel("Componente principal 2")
ax.set_title("Transacoes de teste em 2D (PCA)"); ax.legend()
plt.tight_layout(); plt.savefig("images/dispersao_pca.png", dpi=120); plt.close()
print("variancia explicada pelo PCA:", [round(v, 3) for v in pca.explained_variance_ratio_])

# 2) curvas ROC e Precision-Recall dos dois modelos
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for nome, arq in [("Isolation Forest", "isolation_forest"), ("LOF", "lof")]:
    score = pd.read_csv(f"data/scores_{arq}.csv")["score"]
    fpr, tpr, _ = roc_curve(y_te, score)
    axes[0].plot(fpr, tpr, label=f"{nome} (AUC={roc_auc_score(y_te, score):.3f})")
    prec, rec, _ = precision_recall_curve(y_te, score)
    axes[1].plot(rec, prec, label=f"{nome} (AP={average_precision_score(y_te, score):.3f})")
axes[0].plot([0, 1], [0, 1], "--", color="gray"); axes[0].set_xlabel("Alarmes falsos (FPR)")
axes[0].set_ylabel("Fraudes pegas (TPR)"); axes[0].set_title("Curva ROC"); axes[0].legend()
axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
axes[1].set_title("Curva Precision-Recall"); axes[1].legend()
plt.tight_layout(); plt.savefig("images/curvas_roc_pr.png", dpi=120)
print("graficos salvos em images/: dispersao_pca.png, curvas_roc_pr.png")
