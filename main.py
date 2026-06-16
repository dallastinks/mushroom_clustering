import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    ConfusionMatrixDisplay,
)

print("=" * 60)
print("  SISTEMA DE CLASSIFICAÇÃO DE COGUMELOS")
print("=" * 60)

print("\n[1] Carregando dados...")
df = pd.read_csv("mushroom.csv", sep=";")

print(f"    → {df.shape[0]} amostras carregadas, {df.shape[1]} colunas")
print(f"    → Distribuição da classe alvo:")
print(f"       Comestível (e): {(df['mushroom_type'] == 'e').sum()} amostras")
print(f"       Venenoso   (p): {(df['mushroom_type'] == 'p').sum()} amostras")


print("\n[2] Pré-processamento...")

#  Remover 'veil-type': possui apenas 1 valor único ('p') em todo o dataset.
#     Variáveis constantes têm variância zero e nenhum poder preditivo.
print("    → Removendo 'veil-type' (variável constante, sem poder preditivo)")
df_clean = df.drop(columns=["veil-type"])

#  Tratamento da coluna 'stalk-root' com dados ausentes ('?')
#     2.480 amostras (30,5%) possuem '?' nesta coluna.
#     DECISÃO: manter o '?' como categoria válida e representativa,
#     sem imputação nem remoção de linhas.
#     Justificativa: a ausência de informação é, em si, um padrão relevante
#     para o modelo. Remover essas linhas eliminaria 30% do dataset.
#     O OneHotEncoder tratará '?' como uma categoria legítima.
qtd_ausente = (df_clean["stalk-root"] == "?").sum()
print(f"    → 'stalk-root': {qtd_ausente} registros com valor ausente ('?')")
print(f"       Estratégia: '?' tratado como categoria válida (não removido)")

# 3c. Separação entre características (X) e variável alvo (y)
X = df_clean.drop(columns=["mushroom_type"])
y = df_clean["mushroom_type"]

print(f"    → {X.shape[1]} características utilizadas")

print("\n[3] Divisão treino/teste (80/20)...")

# stratify=y garante que a proporção de classes se mantém em ambos os conjuntos
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"    → Treino: {len(X_train)} amostras")
print(f"    → Teste:  {len(X_test)} amostras")

print("\n[4] Codificando variáveis categóricas (OneHotEncoder)...")

# handle_unknown='ignore': se aparecer uma categoria nova na inferência,
# o encoder simplesmente ignora (todos os bits ficam 0), sem lançar erro.
encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
X_train_enc = encoder.fit_transform(X_train)
X_test_enc  = encoder.transform(X_test)

encoded_cols = encoder.get_feature_names_out(X.columns)
print(f"    → {X_train_enc.shape[1]} colunas binárias geradas após codificação")

print("\n[5] Treinando Random Forest...")

# n_estimators=100: 100 árvores de decisão
# max_depth=None: sem limite de profundidade (melhor para este dataset)
# random_state=42: reprodutibilidade
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=None,
    random_state=42
)
model.fit(X_train_enc, y_train)

print("    → Modelo treinado com sucesso")

print("\n[6] Avaliando o modelo no conjunto de teste...")

y_pred = model.predict(X_test_enc)
acc = accuracy_score(y_test, y_pred)

print(f"\n{'=' * 60}")
print(f"  RESULTADOS DA AVALIAÇÃO")
print(f"{'=' * 60}")
print(f"\n  Acurácia geral: {acc * 100:.2f}%\n")
print("  Relatório de Classificação:")
print(classification_report(y_test, y_pred, target_names=["Comestível (e)", "Venenoso (p)"]))
print("  Matriz de Confusão:")
cm = confusion_matrix(y_test, y_pred, labels=["e", "p"])
print(f"           Predito")
print(f"           Come.  Venen.")
print(f"  Real Come.  {cm[0,0]:4d}   {cm[0,1]:4d}")
print(f"  Real Venen. {cm[1,0]:4d}   {cm[1,1]:4d}")

print("\n[7] Calculando importância das características...")

importances = model.feature_importances_
feature_importance = {feat: 0.0 for feat in X.columns}

for score, name in zip(importances, encoded_cols):
    for orig in X.columns:
        if name.startswith(orig + "_"):
            feature_importance[orig] += score
            break

feats_sorted = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)

print("\n  Top 10 características mais importantes:")
print(f"  {'Característica':<35} {'Importância':>10}")
print(f"  {'-'*45}")
for feat, score in feats_sorted[:10]:
    bar = "█" * int(score * 100)
    print(f"  {feat:<35} {score:>8.4f}  {bar}")


print("\n[8] Gerando gráficos...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Sistema de Classificação de Cogumelos — Random Forest", fontsize=13)

# Gráfico 1: Importância das características
feats, scores = zip(*feats_sorted)
colors = ["#2d6a4f" if s > 0.05 else "#74c69d" for s in scores]
axes[0].barh(list(reversed(feats)), list(reversed(scores)), color=list(reversed(colors)))
axes[0].set_xlabel("Importância Relativa")
axes[0].set_title("Importância das Características")
axes[0].axvline(x=0.05, color="red", linestyle="--", linewidth=0.8, label="Limiar 5%")
axes[0].legend(fontsize=9)

# Gráfico 2: Matriz de confusão
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Comestível", "Venenoso"])
disp.plot(ax=axes[1], colorbar=False, cmap="Greens")
axes[1].set_title("Matriz de Confusão (conjunto de teste)")

plt.tight_layout()
plt.savefig("resultados_cogumelos.png", dpi=150, bbox_inches="tight")
print("    → Gráfico salvo em 'resultados_cogumelos.png'")

plt.show()

def classificar_novo_cogumelo(caracteristicas: dict) -> dict:
    """
    Classifica um cogumelo desconhecido.

    Parâmetros
    ----------
    caracteristicas : dict
        Dicionário com os valores das características do cogumelo.
        Use '?' para stalk-root quando a informação for desconhecida.

    Retorno
    -------
    dict com 'classe', 'label' e 'probabilidade'

    Exemplo
    -------
    resultado = classificar_novo_cogumelo({
        'cap-shape': 'x', 'cap-surface': 's', 'cap-color': 'n',
        'bruises': 't', 'odor': 'p', 'gill-attachment': 'f',
        'gill-spacing': 'c', 'gill-size': 'n', 'gill-color': 'k',
        'stalk-shape': 'e', 'stalk-root': '?',
        'stalk-surface-above-ring': 's', 'stalk-surface-below-ring': 's',
        'stalk-color-above-ring': 'w', 'stalk-color-below-ring': 'w',
        'veil-color': 'w', 'ring-number': 'o', 'ring-type': 'p',
        'spore-print-color': 'k', 'population': 's', 'habitat': 'u'
    })
    """
    entrada = pd.DataFrame([caracteristicas])
    entrada_enc = encoder.transform(entrada)
    classe = model.predict(entrada_enc)[0]
    proba = model.predict_proba(entrada_enc)[0]
    classes = model.classes_
    prob_dict = dict(zip(classes, proba))

    label = "VENENOSO ⚠️" if classe == "p" else "COMESTÍVEL ✅"
    return {
        "classe": classe,
        "label": label,
        "probabilidade_comestivel": round(prob_dict.get("e", 0) * 100, 2),
        "probabilidade_venenoso": round(prob_dict.get("p", 0) * 100, 2),
    }

print("\n[9] Exemplo de inferência com cogumelo desconhecido...")
print("    (stalk-root = '?' simulando dado ausente)\n")

exemplo = {
    "cap-shape": "x",
    "cap-surface": "s",
    "cap-color": "n",
    "bruises": "t",
    "odor": "p",          # odor picante → forte indicador de veneno
    "gill-attachment": "f",
    "gill-spacing": "c",
    "gill-size": "n",
    "gill-color": "k",
    "stalk-shape": "e",
    "stalk-root": "?",    # dado ausente — tratado como categoria válida
    "stalk-surface-above-ring": "s",
    "stalk-surface-below-ring": "s",
    "stalk-color-above-ring": "w",
    "stalk-color-below-ring": "w",
    "veil-color": "w",
    "ring-number": "o",
    "ring-type": "p",
    "spore-print-color": "k",
    "population": "s",
    "habitat": "u",
}

resultado = classificar_novo_cogumelo(exemplo)
print(f"  Resultado: {resultado['label']}")
print(f"  Probabilidade comestível: {resultado['probabilidade_comestivel']}%")
print(f"  Probabilidade venenoso:   {resultado['probabilidade_venenoso']}%")

print(f"\n{'=' * 60}")
print("  Execução concluída.")
print(f"{'=' * 60}\n")