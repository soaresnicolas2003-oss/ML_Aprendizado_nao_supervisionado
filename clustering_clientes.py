"""Clustering de clientes fictícios de banco com k-means.

Exemplo didático de aprendizado não supervisionado: o algoritmo recebe apenas
duas variáveis (valor investido e acessos ao app por mês), sem nenhum rótulo,
e agrupa os clientes por semelhança. Os dados são SIMULADOS.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

SEMENTE = 42
K = 4

# 1) Gerar clientes fictícios ------------------------------------------------
# (média valor, desvio valor, média acessos, desvio acessos) por perfil simulado.
# O nome do perfil NÃO entra na tabela: seria um gabarito.
rng = np.random.default_rng(SEMENTE)
perfis = [
    (80000, 20000, 18, 6),
    (80000, 20000, 6, 3),
    (6000, 4000, 18, 6),
    (6000, 4000, 6, 3),
]
partes = [
    pd.DataFrame({
        "valor_investido": rng.normal(mv, dv, 100),
        "acessos_app": rng.normal(ma, da, 100),
    })
    for mv, dv, ma, da in perfis
]
df = pd.concat(partes, ignore_index=True).clip(lower=0)
df["acessos_app"] = df["acessos_app"].round()

# 2) Padronizar as escalas ----------------------------------------------------
# Sem isso, o valor investido (milhares) dominaria a distância frente aos acessos (dezenas).
X = StandardScaler().fit_transform(df[["valor_investido", "acessos_app"]])

# 3) Agrupar com k-means ------------------------------------------------------
modelo = KMeans(n_clusters=K, random_state=SEMENTE, n_init=10)
df["grupo"] = modelo.fit_predict(X)

# 4) Resumir cada grupo (aqui começa a interpretação humana) ------------------
resumo = df.groupby("grupo")[["valor_investido", "acessos_app"]].mean().round(0)
resumo["clientes"] = df["grupo"].value_counts().sort_index()
med_v, med_a = resumo["valor_investido"].median(), resumo["acessos_app"].median()
# Rótulos apenas descritivos, derivados dos números; o significado de negócio é decisão humana.
resumo["descricao"] = [
    f"{'Alto' if v > med_v else 'Baixo'} valor, uso {'frequente' if a > med_a else 'esporádico'}"
    for v, a in zip(resumo["valor_investido"], resumo["acessos_app"])
]
print(resumo)
print(f"\nSilhouette (k={K}): {silhouette_score(X, df['grupo']):.2f}")

# 5) Gráfico antes/depois -----------------------------------------------------
cores = ["#2a9d8f", "#457b9d", "#e76f51", "#8e6bbf"]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 8), sharex=True, sharey=True)
a1.scatter(df.valor_investido, df.acessos_app, color="gray", alpha=0.5, s=20)
a1.set_title("Antes: dados sem gabarito")
for g, linha in resumo.iterrows():
    p = df[df.grupo == g]
    a2.scatter(p.valor_investido, p.acessos_app, color=cores[g], alpha=0.65, s=20, label=linha["descricao"])
a2.scatter(resumo.valor_investido, resumo.acessos_app, color="black", marker="X", s=150, label="Centro do grupo")
a2.set_title(f"Depois: grupos encontrados (k = {K})")
a2.legend(fontsize=9)
for a in (a1, a2):
    a.set_ylabel("Acessos ao app por mês")
    a.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"R$ {int(x / 1000)} mil"))
plt.tight_layout()
plt.savefig("images/clusters.png", dpi=200)
