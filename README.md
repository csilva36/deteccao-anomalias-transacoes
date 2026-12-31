# Detecção de Anomalias em Transações em Python

Projeto da trilha **Santander - Dados com Python e IA** (DIO): pipeline completo de
detecção de fraudes/anomalias em transações financeiras, da exploração dos dados à
comparação de modelos com métricas adequadas a dados desbalanceados.

## Problema e abordagem

Fraudes representam cerca de **0,17%** das transações. Com esse desbalanceamento,
acurácia não é uma métrica útil (prever "tudo normal" acerta 99,83% e não detecta
fraude alguma). A abordagem usa modelos **não supervisionados** de detecção de
anomalias, que aprendem o padrão das transações normais e apontam o que foge dele:

- **Isolation Forest** — isola pontos estranhos com cortes aleatórios.
- **LOF (Local Outlier Factor)** — compara a densidade local de cada transação
  com a dos vizinhos.

Os dados são **sintéticos**, gerados com `make_classification` no formato do dataset
Credit Card Fraud Detection (Kaggle): `Time`, `V1`–`V10`, `Amount`, `Class`, com
60.000 transações e 0,17% de fraudes. O mesmo pipeline roda no CSV real trocando a
etapa 1 pela leitura do arquivo.

## Como executar

```bash
pip install -r requirements.txt
python etapa1_exploracao.py        # gera os dados e a análise exploratória
python etapa2_preprocessamento.py  # ausentes, features novas, escala, treino/teste
python etapa3_modelos.py           # treina Isolation Forest e LOF
python etapa4_avaliacao.py         # métricas e ajuste de limiar
python etapa5_visualizacoes.py     # gráficos em images/
```

Também há o `notebook.ipynb` com todas as etapas comentadas.

## Resultados

Teste com 18.000 transações (31 fraudes), limiar padrão (`contamination=0,0017`):

| Modelo | Fraudes pegas | Alarmes falsos | Precision | Recall | F1 | AUC-ROC | AUC-PR |
|---|---|---|---|---|---|---|---|
| Isolation Forest | 2/31 | 35 | 0,054 | 0,065 | 0,059 | 0,810 | 0,024 |
| LOF | 5/31 | 16 | 0,238 | 0,161 | 0,192 | 0,989 | 0,236 |

Com **ajuste de limiar** (varredura do score buscando o melhor F1, dica da página
do projeto):

| Modelo | Fraudes pegas | Alarmes falsos | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Isolation Forest | 2/31 | 7 | 0,222 | 0,065 | 0,100 |
| **LOF** | **18/31** | 68 | 0,209 | **0,581** | **0,308** |

Gráficos em `images/`: distribuição das classes, dispersão PCA e curvas
ROC/Precision-Recall.

## Conclusões

- **LOF foi o melhor modelo** nos dados sintéticos: AUC-ROC 0,989 mostra que ele
  ordena bem os suspeitos; o gargalo era o ponto de corte.
- **Ajuste de limiar importou mais que a troca de modelo**: o Recall do LOF saltou
  de 0,161 para 0,581 ao escolher o limiar pelo F1, ao custo de mais alarmes
  falsos — troca típica em detecção de fraude, onde perder uma fraude custa mais
  que revisar um alarme.
- A dispersão PCA mostra as fraudes espalhadas dentro da nuvem normal: não há
  grupo separado, o que explica a dificuldade dos dois modelos.
- Variáveis que mais separaram as classes: `V9`, `V10`, `V6` e o valor da
  transação (média de R$ 118,75 na fraude contra R$ 44,98 na normal).

### Limitações e possíveis melhorias

- Dados sintéticos simplificam o problema; validar no dataset real do Kaggle.
- Testar One-Class SVM e Autoencoder, citados no roteiro.
- Balanceamento (SMOTE, class_weight) e modelo supervisionado para comparação.
- Explicabilidade com SHAP e validação cruzada estratificada.
- Custo assimétrico: otimizar o limiar pelo custo de fraude perdida × revisão.

## Tecnologias

Python 3.12, pandas, numpy, matplotlib, seaborn, scikit-learn.

## Estrutura

```
├── README.md
├── requirements.txt
├── notebook.ipynb
├── etapa1_exploracao.py ... etapa5_visualizacoes.py
├── data/      # amostra e conjuntos de treino/teste gerados
├── models/    # scaler e modelos treinados (.pkl)
└── images/    # gráficos salvos
```
