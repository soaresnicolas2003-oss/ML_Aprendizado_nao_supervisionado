# Aprendizado não supervisionado na prática: clustering de clientes (k-means)

Projeto didático que mostra como um algoritmo agrupa clientes **sem gabarito**: ele recebe apenas duas variáveis e encontra grupos por semelhança. Nasceu de um carrossel de LinkedIn feito no curso AI Fluency (Anthropic Academy), disponível em [`docs/`](docs/carrossel-aprendizado-nao-supervisionado.pdf).

> **Os dados são fictícios.** Foram simulados a partir de quatro perfis definidos por mim, então o exemplo demonstra o método e não prova descobertas reais.

## O que o código faz

1. Gera 400 clientes fictícios (100 por perfil) com duas variáveis: valor investido (R$) e acessos ao app por mês. O nome do perfil não entra na tabela, porque seria um gabarito.
2. Padroniza as escalas (`StandardScaler`), para o valor investido não dominar o cálculo de distância.
3. Agrupa com `KMeans` (k = 4).
4. Resume cada grupo pelas médias, que é onde começa a interpretação humana.
5. Gera o gráfico antes/depois em `images/clusters.png`.

## Resultado (semente 42)

| Grupo | Valor investido médio | Acessos/mês | Clientes | Descrição |
|---|---|---|---|---|
| 0 | R$ 79.131 | 20 | 75 | Alto valor, uso frequente |
| 1 | R$ 6.719 | 7 | 133 | Baixo valor, uso esporádico |
| 2 | R$ 80.118 | 7 | 121 | Alto valor, uso esporádico |
| 3 | R$ 5.939 | 20 | 71 | Baixo valor, uso frequente |

Silhouette da execução: 0,54. A numeração dos grupos é arbitrária e pode mudar com outra versão do scikit-learn.

![Antes e depois do k-means](images/clusters.png)

## Como rodar

```bash
pip install -r requirements.txt
python clustering_clientes.py
```

## Limitações

- Os grupos têm sobreposição de propósito, mas, como os perfis foram criados por mim, o algoritmo "descobre" estrutura que eu mesmo coloquei.
- O número de grupos (k = 4) foi escolhido porque sei quantos perfis simulei. Com dados reais, esse número é uma decisão a testar (por exemplo, com o método do cotovelo e a silhouette).
- Os nomes dos grupos descrevem apenas o que as duas variáveis mostram. Atribuir perfil de risco ou motivação exigiria outras variáveis.

## Próximos passos possíveis

- Comparar diferentes valores de k.
- Testar com um conjunto de dados público real.
- Explorar as outras técnicas não supervisionadas: redução de dimensionalidade e regras de associação.
