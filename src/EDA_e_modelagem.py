#%%
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import pickle
from fpdf import FPDF
import os
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import root_mean_squared_error
# %%
df = pd.read_csv("../data/desafio_indicium_imdb.csv")
df.head()
df.info()
df.describe()

# Limpeza inicial
# %%
df = df.drop(columns=["Unnamed: 0"])
# %%
df["Released_Year"] = pd.to_numeric(df["Released_Year"], errors="coerce")
# %%
df["Runtime"] = df["Runtime"].str.replace(" min", "", regex=False).astype(float)
# %%
df["Gross"] = df["Gross"].str.replace(",", "", regex=False)
df["Gross"] = pd.to_numeric(df["Gross"], errors="coerce")
# %%
df["Certificate"] = df["Certificate"].fillna("Not Rated")
# %%
df_clean = df.copy()
df_clean.info()
df_clean.describe()
#%%
#Estatísticas chave
numeric_cols = ["Released_Year","Runtime","IMDB_Rating","Meta_score","No_of_Votes","Gross"]
desc = df_clean[numeric_cols].describe()
#%%
# Correlações
corr = df_clean[numeric_cols].corr()
#%%
# Gêneros (separados por vírgula) – contagem e métricas
genres_exploded = (
    df_clean.assign(Genre=df_clean["Genre"].astype(str).str.split(", "))
    .explode("Genre")
)
#%%
top_genres = genres_exploded["Genre"].value_counts().head(8).index.tolist()
genre_stats = (
    genres_exploded[genres_exploded["Genre"].isin(top_genres)]
    .groupby("Genre")["IMDB_Rating"]
    .agg(["count","mean","median"])
    .sort_values("mean", ascending=False)
)
#%%
pdf = FPDF()
pdf.set_auto_page_break(auto=True, margin=15)
pdf.add_page()
pdf.set_font("Arial", 'B', 16)

# Título do Relatório
pdf.cell(0, 10, "Desafio Cientista de Dados - Relatório de Análise de Filmes", ln=True, align="C")
pdf.ln(10)

# Sumário
pdf.set_font("Arial", 'B', 14)
pdf.cell(0, 10, "Sumário", ln=True)
pdf.set_font("Arial", '', 12)
sumario = [
    "1. Estatísticas Descritivas",
    "2. Nota média por gênero",
    "3. Quantidade de filmes por gênero",
    "4. Matriz de Correlação",
    "5. Distribuição das notas IMDB",
    "6. Distribuição das notas dos críticos (Meta_score)",
    "7. Distribuição do tempo de duração",
    "8. Distribuição da bilheteria (Gross)",
    "9. Top 10 gêneros mais frequentes",
    "10. Relação entre IMDB Rating e Meta_score",
    "11. Relação entre nº de votos e bilheteria",
    "12. Evolução da nota média IMDB ao longo dos anos"
]
for item in sumario:
    pdf.cell(0, 8, item, ln=True)
pdf.add_page()

# Função para salvar gráficos temporariamente
def salvar_grafico(fig, nome):
    caminho = f"{nome}.png"
    fig.savefig(caminho, bbox_inches='tight')
    plt.close(fig)
    return caminho

# Função para adicionar gráfico e explicação no PDF
def adicionar_grafico_pdf(titulo, descricao, caminho_imagem):
    pdf.set_font("Arial", 'B', 14)
    pdf.multi_cell(0, 10, titulo)
    pdf.ln(2)
    pdf.image(caminho_imagem, w=180)
    pdf.ln(2)
    pdf.set_font("Arial", '', 12)
    pdf.multi_cell(0, 7, descricao)
    pdf.ln(10)

# 1. Estatísticas Descritivas
desc = df.select_dtypes(include=["number"]).describe().T

fig, ax = plt.subplots(figsize=(11,6))
sns.heatmap(np.round(desc,2), annot=True, fmt=".2f", cmap="Blues", cbar=True, linewidths=0.5, linecolor="gray",
            xticklabels=desc.columns, yticklabels=desc.index)
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
caminho = salvar_grafico(fig, "estatisticas_descritivas")

descricao = ("O heatmap apresenta estatísticas descritivas das variáveis numéricas do dataset, "
             "incluindo média, mediana, desvio padrão, mínimo, máximo e quartis. "
             "Ele ajuda a identificar padrões gerais, dispersão e possíveis valores discrepantes (outliers).")
adicionar_grafico_pdf("1. Estatísticas Descritivas", descricao, caminho)

# 2. Nota média por gênero (Top 8)
# Selecionar top 8 gêneros pela contagem
top_genres = genres_exploded["Genre"].value_counts().head(8).index.tolist()
# Filtrar e agrupar
genre_stats = (
    genres_exploded[genres_exploded["Genre"].isin(top_genres)]
    .groupby("Genre")["IMDB_Rating"]
    .agg(["count","mean","median"])
)
# Garantir que a ordem no gráfico seja a mesma do top 8
genre_stats = genre_stats.loc[top_genres]
# Gráfico
fig, ax = plt.subplots(figsize=(9,6))
plt.bar(genre_stats.index, genre_stats["mean"], color="skyblue", edgecolor="black")
plt.errorbar(
    genre_stats.index,
    genre_stats["mean"],
    yerr=genre_stats["mean"] - genre_stats["median"],
    fmt='o',
    color="red",
    label="Diferença média-mediana"
)
plt.title("Top 8 Gêneros – Média de IMDB_Rating")
plt.ylabel("Nota média IMDB")
plt.xticks(rotation=45, ha="right")
plt.legend()
caminho = salvar_grafico(fig, "nota_media_top8_genero")

descricao = (
    "Este gráfico mostra a nota média dos filmes para os 8 gêneros mais frequentes. "
    "O ponto vermelho indica a diferença entre a média e a mediana, mostrando possíveis assimetrias "
    "na distribuição das notas por gênero. Permite identificar quais gêneros são mais bem avaliados pelo público."
)
adicionar_grafico_pdf("2. Nota média por gênero", descricao, caminho)


# 3. Quantidade de filmes por gênero
fig, ax = plt.subplots(figsize=(8,5))
plt.barh(genre_stats.index, genre_stats["count"], color="lightgreen", edgecolor="black")
plt.title("Quantidade de filmes no Top Gêneros")
plt.xlabel("Número de filmes")
plt.gca().invert_yaxis()
caminho = salvar_grafico(fig, "quantidade_filmes_genero")

descricao = ("O gráfico representa o número de filmes em cada gênero, permitindo identificar os "
             "gêneros mais produzidos. O uso de barras horizontais facilita a leitura, destacando os "
             "gêneros mais populares.")
adicionar_grafico_pdf("3. Quantidade de filmes por gênero", descricao, caminho)

# 4. Matriz de Correlação
fig, ax = plt.subplots(figsize=(10,8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5, linecolor="gray")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
caminho = salvar_grafico(fig, "matriz_correlacao")

descricao = ("A matriz de correlação mostra como as variáveis estão relacionadas entre si. Valores "
             "próximos de 1 ou -1 indicam forte correlação positiva ou negativa. "
             "Isso ajuda a identificar variáveis redundantes ou relacionadas ao desempenho financeiro e notas.")
adicionar_grafico_pdf("4. Matriz de Correlação", descricao, caminho)

# 5. Distribuição das notas IMDB
media = df["IMDB_Rating"].mean()
mediana = df["IMDB_Rating"].median()
fig, ax = plt.subplots(figsize=(10,5))
sns.histplot(df["IMDB_Rating"], bins=15, kde=True, color="teal", alpha=0.7)
plt.axvline(media, color="red", linestyle="--", linewidth=2, label=f"Média: {media:.2f}")
plt.axvline(mediana, color="orange", linestyle=":", linewidth=2, label=f"Mediana: {mediana:.2f}")
plt.title("Distribuição das notas IMDB")
plt.xlabel("Nota IMDB")
plt.ylabel("Frequência")
plt.legend()
caminho = salvar_grafico(fig, "distribuicao_imdb")

descricao = ("Mostra a distribuição das notas atribuídas pelo público. As linhas verticais indicam "
             "média (vermelha) e mediana (laranja), permitindo identificar se a distribuição é simétrica "
             "ou assimétrica, bem como a presença de valores extremos.")
adicionar_grafico_pdf("5. Distribuição das notas IMDB", descricao, caminho)

# 6. Distribuição das notas dos críticos (Meta_score)
media = df["Meta_score"].mean()
mediana = df["Meta_score"].median()
fig, ax = plt.subplots(figsize=(10,5))
sns.histplot(df["Meta_score"], bins=15, kde=True, color="teal", alpha=0.7)
plt.axvline(media, color="red", linestyle="--", linewidth=2, label=f"Média: {media:.2f}")
plt.axvline(mediana, color="orange", linestyle=":", linewidth=2, label=f"Mediana: {mediana:.2f}")
plt.title("Distribuição das notas dos críticos (Meta_score)")
plt.xlabel("Meta_score")
plt.ylabel("Frequência")
plt.legend()
caminho = salvar_grafico(fig, "distribuicao_meta_score")

descricao = ("Este gráfico mostra como os críticos avaliaram os filmes. Comparando com as notas IMDB, "
             "podemos observar diferenças entre a opinião do público e dos críticos.")
adicionar_grafico_pdf("6. Distribuição das notas dos críticos (Meta_score)", descricao, caminho)

# 7. Distribuição do tempo de duração
media = df["Runtime"].mean()
mediana = df["Runtime"].median()
fig, ax = plt.subplots(figsize=(10,5))
sns.histplot(df["Runtime"], bins=20, kde=False, color="darkslateblue", edgecolor="black", alpha=0.7)
plt.axvline(media, color="red", linestyle="--", linewidth=2, label=f"Média: {media:.1f} min")
plt.axvline(mediana, color="orange", linestyle=":", linewidth=2, label=f"Mediana: {mediana:.1f} min")
plt.title("Distribuição do tempo de duração (min)")
plt.xlabel("Tempo de duração (min)")
plt.ylabel("Frequência")
plt.legend()
caminho = salvar_grafico(fig, "distribuicao_runtime")

descricao = ("Visualiza a distribuição da duração dos filmes em minutos, destacando filmes muito curtos ou muito longos "
             "e comparando com a média e a mediana.")
adicionar_grafico_pdf("7. Distribuição do tempo de duração", descricao, caminho)

# 8. Distribuição da bilheteria (Gross)
media = df["Gross"].dropna().mean()
mediana = df["Gross"].dropna().median()
fig, ax = plt.subplots(figsize=(10,5))
sns.histplot(df["Gross"].dropna(), bins=30, kde=True, color="darkgreen", edgecolor="black", alpha=0.7, log_scale=True)
plt.axvline(media, color="red", linestyle="--", linewidth=2, label=f"Média: {media:,.0f}")
plt.axvline(mediana, color="orange", linestyle=":", linewidth=2, label=f"Mediana: {mediana:,.0f}")
plt.title("Distribuição da bilheteria (Gross) - Escala Log")
plt.xlabel("Bilheteria (Gross) [escala log]")
plt.ylabel("Frequência")
plt.legend()
caminho = salvar_grafico(fig, "distribuicao_gross")

descricao = ("A bilheteria varia muito, então a escala logarítmica é usada. Mostra como a receita está distribuída "
             "e identifica filmes de alto desempenho financeiro.")
adicionar_grafico_pdf("8. Distribuição da bilheteria (Gross)", descricao, caminho)

# 9. Top 10 gêneros mais frequentes
top_genres = df["Genre"].value_counts().head(10)
fig, ax = plt.subplots(figsize=(12,6))
bars = plt.bar(top_genres.index, top_genres.values, color="mediumslateblue", edgecolor="black", alpha=0.8)
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 5, int(yval), ha='center', fontsize=10, fontweight="bold")
plt.title("Top 10 gêneros mais frequentes")
plt.xlabel("Gênero")
plt.ylabel("Quantidade de Filmes")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
caminho = salvar_grafico(fig, "top10_generos")

descricao = ("Mostra os 10 gêneros mais comuns, com a quantidade exata de filmes indicada acima das barras, "
             "facilitando a leitura e análise de frequência.")
adicionar_grafico_pdf("9. Top 10 gêneros mais frequentes", descricao, caminho)

# 10. Relação entre IMDB Rating e Meta_score
media_meta = df["Meta_score"].mean()
media_imdb = df["IMDB_Rating"].mean()

def quadrante(row):
    if row["Meta_score"] >= media_meta and row["IMDB_Rating"] >= media_imdb:
        return "Bom para ambos"
    elif row["Meta_score"] >= media_meta and row["IMDB_Rating"] < media_imdb:
        return "Crítico gosta, público não"
    elif row["Meta_score"] < media_meta and row["IMDB_Rating"] >= media_imdb:
        return "Público gosta, crítico não"
    else:
        return "Abaixo da média"

df["Quadrante"] = df.apply(quadrante, axis=1)
fig, ax = plt.subplots(figsize=(8,6))
sns.scatterplot(x="Meta_score", y="IMDB_Rating", data=df, hue="Quadrante",
                palette={"Bom para ambos":"green",
                         "Crítico gosta, público não":"blue",
                         "Público gosta, crítico não":"orange",
                         "Abaixo da média":"red"}, s=70, alpha=0.7, edgecolor="black")
plt.axvline(media_meta, color="black", linestyle="--")
plt.axhline(media_imdb, color="black", linestyle="--")
plt.title("Relação entre IMDB Rating e Meta_score por Quadrantes")
plt.xlabel("Meta_score")
plt.ylabel("IMDB Rating")
plt.legend(title="Quadrante")
plt.tight_layout()
caminho = salvar_grafico(fig, "imdb_vs_meta")

descricao = ("Mostra a relação entre notas do público e críticas, dividindo em quadrantes: "
             "Bom para ambos, Crítico gosta mas público não, Público gosta mas crítico não, Abaixo da média. "
             "Isso ajuda a identificar discrepâncias entre público e críticos.")
adicionar_grafico_pdf("10. Relação entre IMDB Rating e Meta_score", descricao, caminho)

# 11. Relação entre nº de votos e bilheteria
media_votes = df["No_of_Votes"].median()
media_gross = df["Gross"].median()

def quadrante_votes(row):
    if row["No_of_Votes"] >= media_votes and row["Gross"] >= media_gross:
        return "Muitos votos, alta bilheteria"
    elif row["No_of_Votes"] >= media_votes and row["Gross"] < media_gross:
        return "Muitos votos, baixa bilheteria"
    elif row["No_of_Votes"] < media_votes and row["Gross"] >= media_gross:
        return "Poucos votos, alta bilheteria"
    else:
        return "Poucos votos, baixa bilheteria"

df["Quadrante_votes"] = df.apply(quadrante_votes, axis=1)
fig, ax = plt.subplots(figsize=(8,6))
sns.scatterplot(x="No_of_Votes", y="Gross", data=df, hue="Quadrante_votes",
                palette={"Muitos votos, alta bilheteria":"green",
                         "Muitos votos, baixa bilheteria":"blue",
                         "Poucos votos, alta bilheteria":"orange",
                         "Poucos votos, baixa bilheteria":"red"}, s=70, alpha=0.7, edgecolor="black")
plt.axvline(media_votes, color="black", linestyle="--")
plt.axhline(media_gross, color="black", linestyle="--")
plt.xscale("log")
plt.yscale("log")
plt.title("Relação entre nº de votos e bilheteria por Quadrantes")
plt.xlabel("Número de Votos (log)")
plt.ylabel("Bilheteria (Gross) (log)")
plt.legend(title="Quadrante")
plt.tight_layout()
caminho = salvar_grafico(fig, "votos_vs_gross")

descricao = ("Mostra a relação entre popularidade (votos) e bilheteria. Os quadrantes permitem classificar filmes em "
             "Muitos votos/alta bilheteria, Muitos votos/baixa bilheteria, Poucos votos/alta bilheteria e Poucos votos/baixa bilheteria.")
adicionar_grafico_pdf("11. Relação entre nº de votos e bilheteria", descricao, caminho)

# 12. Evolução da nota média IMDB ao longo dos anos
df_yearly = df.groupby("Released_Year").agg({"IMDB_Rating":"mean","Series_Title":"count"}).dropna()
df_yearly.rename(columns={"IMDB_Rating":"Nota_Media","Series_Title":"Qtd_Filmes"}, inplace=True)
fig, ax = plt.subplots(figsize=(12,6))
norm = plt.Normalize(df_yearly["Nota_Media"].min(), df_yearly["Nota_Media"].max())
colors = plt.cm.viridis(norm(df_yearly["Nota_Media"].values))
for i in range(len(df_yearly)-1):
    ax.plot(df_yearly.index[i:i+2], df_yearly["Nota_Media"].values[i:i+2], color=colors[i], linewidth=2.5, alpha=0.9)
sizes = df_yearly["Qtd_Filmes"].values * 5
scatter = ax.scatter(df_yearly.index, df_yearly["Nota_Media"], c=colors, s=sizes, edgecolor="black", alpha=0.7)
ax.set_title("Evolução da nota média IMDB ao longo dos anos")
ax.set_xlabel("Ano de Lançamento")
ax.set_ylabel("Nota Média IMDB")
plt.xticks(rotation=45)
sm = plt.cm.ScalarMappable(cmap="viridis", norm=norm)
sm.set_array(df_yearly["Nota_Media"].values)
cbar = fig.colorbar(sm, ax=ax)
cbar.set_label("Nota Média IMDB")
adicionar_grafico_pdf("12. Evolução da nota média IMDB ao longo dos anos",
                      "Mostra a tendência da nota média IMDB por ano. A cor indica a nota média e o tamanho do marcador representa a quantidade de filmes lançados. Permite identificar tendências ao longo do tempo.",
                      salvar_grafico(fig, "evolucao_imdb"))

# Salvar PDF
pdf.output("EDA_IMDB_Indicium_Mariana.pdf")

# Limpar imagens temporárias
for file in os.listdir():
    if file.endswith(".png"):
        os.remove(file)

print("PDF gerado com sucesso!")
# %%
# Filmes recomendados
filmes_recomendados = df[(df["IMDB_Rating"] >= 8) & (df["Meta_score"] >= 70) & (df["No_of_Votes"] >= 50000)]
filmes_recomendados = filmes_recomendados.sort_values(by=["IMDB_Rating", "Meta_score"], ascending=False)

print("Top 5 filmes recomendados:")
print(filmes_recomendados[["Series_Title", "IMDB_Rating", "Meta_score", "No_of_Votes"]].head())
#%%
# Análise de bilheteria
media_votes = df["No_of_Votes"].median()
media_gross = df["Gross"].median()

def quadrante_votes(row):
    if row["No_of_Votes"] >= media_votes and row["Gross"] >= media_gross:
        return "Muitos votos, alta bilheteria"
    elif row["No_of_Votes"] >= media_votes and row["Gross"] < media_gross:
        return "Muitos votos, baixa bilheteria"
    elif row["No_of_Votes"] < media_votes and row["Gross"] >= media_gross:
        return "Poucos votos, alta bilheteria"
    else:
        return "Poucos votos, baixa bilheteria"

df["Quadrante_votes"] = df.apply(quadrante_votes, axis=1)

plt.figure(figsize=(8,6))
sns.scatterplot(
    x="No_of_Votes", y="Gross", data=df,
    hue="Quadrante_votes",
    palette={
        "Muitos votos, alta bilheteria":"green",
        "Muitos votos, baixa bilheteria":"blue",
        "Poucos votos, alta bilheteria":"orange",
        "Poucos votos, baixa bilheteria":"red"
    },
    s=70, alpha=0.7, edgecolor="black"
)
plt.xscale("log")
plt.yscale("log")
plt.title("💰 Relação entre nº de votos e bilheteria por Quadrantes", fontsize=16, fontweight="bold")
plt.xlabel("Número de Votos (log)", fontsize=12)
plt.ylabel("Bilheteria (Gross) (log)", fontsize=12)
plt.legend(title="Quadrante", fontsize=10, title_fontsize=12)
plt.tight_layout()
plt.show()
#%%

# Tendência temporal do IMDB
df_yearly = df.groupby("Released_Year").agg({
    "IMDB_Rating":"mean",
    "Series_Title":"count"
}).dropna()
df_yearly.rename(columns={"IMDB_Rating":"Nota_Media", "Series_Title":"Qtd_Filmes"}, inplace=True)

fig, ax = plt.subplots(figsize=(12,6))
norm = plt.Normalize(df_yearly["Nota_Media"].min(), df_yearly["Nota_Media"].max())
colors = plt.cm.viridis(norm(df_yearly["Nota_Media"].values))
sizes = df_yearly["Qtd_Filmes"].values * 5

for i in range(len(df_yearly)-1):
    ax.plot(df_yearly.index[i:i+2], df_yearly["Nota_Media"].values[i:i+2], color=colors[i], linewidth=2.5, alpha=0.9)
ax.scatter(df_yearly.index, df_yearly["Nota_Media"], c=colors, s=sizes, edgecolor="black", alpha=0.7)

ax.set_title("📈 Evolução da nota média IMDB ao longo dos anos", fontsize=16, fontweight="bold")
ax.set_xlabel("Ano de Lançamento", fontsize=12)
ax.set_ylabel("Nota Média IMDB", fontsize=12)
plt.xticks(rotation=45)

sm = plt.cm.ScalarMappable(cmap="viridis", norm=norm)
sm.set_array(df_yearly["Nota_Media"].values)
fig.colorbar(sm, ax=ax, label="Nota Média IMDB")

for qtd in [5, 10, 20]:
    ax.scatter([], [], c="gray", alpha=0.7, s=qtd*5, label=f"{qtd} filmes")
ax.legend(title="Número de filmes por ano", fontsize=10, title_fontsize=12, loc="upper left")

plt.tight_layout()
plt.show()
#%%

# Insights da coluna Overview
# Tamanho do resumo
df["Overview_Length"] = df["Overview"].apply(lambda x: len(str(x).split()))
print("Top 5 filmes com Overview mais longo:")
print(df[["Series_Title", "Overview_Length"]].sort_values(by="Overview_Length", ascending=False).head())

# Inferência de gênero a partir do Overview
vectorizer = CountVectorizer(stop_words='english', max_features=5000)
X = vectorizer.fit_transform(df["Overview"].fillna(""))
y = df["Genre"].fillna("Unknown")

model = MultinomialNB()
model.fit(X, y)

novo_overview = ["A young hero travels through space to save the galaxy"]
X_new = vectorizer.transform(novo_overview)
print("Gênero previsto para o novo resumo:", model.predict(X_new)[0])


# %%
# Previsão da nota do IMDB #

# Tipo de problema #
# Estamos tentando prever a nota do IMDB, que é uma variável contínua.
# Portanto, é um problema de regressão.

# Variáveis e transformações #
# Meta_score -> nota dos críticos
# No_of_Votes -> log-transform para reduzir efeito de outliers
# Runtime -> duração do filme
# Genre -> One-Hot Encoding
# Released_Year -> ano de lançamento
# Gross -> log-transform
# Overview_Length -> número de palavras no resumo

# Transformações recomendadas:
# - Normalização / padronização de variáveis contínuas
# - One-Hot Encoding para categóricas
# - Log-transform para variáveis assimétricas


# Tipo de modelo e escolha #
# Modelos possíveis:

# Regressão Linear #
# Prós: fácil de interpretar, rápido de treinar.
# Contras: não captura relações não-lineares, sensível a outliers.

# Random Forest Regressor #
# Prós: lida bem com não-linearidades, não precisa de normalização, robusto a outliers.
# Contras: mais lento, menos interpretável que regressão linear.

# Gradient Boosting / XGBoost / LightGBM #
# Prós: alta performance, captura relações complexas, lida bem com missing values.
# Contras: mais complexo, exige ajuste de hiperparâmetros.

# Medida de performance #
# RMSE -> penaliza erros grandes, métrica na escala da nota do IMDB
# MAE -> menos sensível a outliers
# R² -> quanto da variabilidade do alvo é explicada
# Escolha sugerida: RMSE
#%%
# Preparar os dados
df_model = df.copy()
#%%
# Variáveis selecionadas
features = ["Meta_score", "No_of_Votes", "Runtime", "Gross", "Overview_Length", "Genre", "Released_Year"]
target = "IMDB_Rating"
#%%
# Criar coluna Overview_Length
df_model["Overview_Length"] = df_model["Overview"].apply(lambda x: len(str(x).split()))
#%%
# Preencher missing values
df_model["Meta_score"] = df_model["Meta_score"].fillna(df_model["Meta_score"].median())
df_model["Runtime"] = df_model["Runtime"].fillna(df_model["Runtime"].median())
df_model["Gross"] = df_model["Gross"].fillna(df_model["Gross"].median())
df_model["No_of_Votes"] = df_model["No_of_Votes"].fillna(df_model["No_of_Votes"].median())
df_model["Genre"] = df_model["Genre"].fillna("Unknown")
df_model["Released_Year"] = df_model["Released_Year"].fillna(df_model["Released_Year"].median())
#%%
# Log-transform para reduzir assimetria
df_model["No_of_Votes_log"] = np.log1p(df_model["No_of_Votes"])
df_model["Gross_log"] = np.log1p(df_model["Gross"])
#%%
# Variáveis finais
X = df_model[["Meta_score", "No_of_Votes_log", "Runtime", "Gross_log", "Overview_Length", "Genre", "Released_Year"]]
y = df_model[target]
#%%
# Pipeline para One-Hot Encoding
categorical_features = ["Genre"]
numeric_features = ["Meta_score", "No_of_Votes_log", "Runtime", "Gross_log", "Overview_Length", "Released_Year"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ], remainder="passthrough"
)
#%%
# Dividir treino e teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
#%%
# Treinar Random Forest
model = Pipeline([
    ("preprocess", preprocessor),
    ("regressor", RandomForestRegressor(n_estimators=200, random_state=42))
])
model.fit(X_train, y_train)
#%%
y_pred = model.predict(X_test)
rmse = root_mean_squared_error(y_test, y_pred)
print(f"RMSE: {rmse:.2f}")
#%%
# Importância das variáveis
encoded_features = model.named_steps["preprocess"].get_feature_names_out()
importances = model.named_steps["regressor"].feature_importances_
feature_importance = pd.DataFrame({"Feature": encoded_features, "Importance": importances}).sort_values(by="Importance", ascending=False)
print("Top 10 variáveis mais importantes:")
print(feature_importance.head(10))
#%% 
# Supondo um filme com as seguintes características:
# Dados do filme
filme = {
    'Series_Title': 'The Shawshank Redemption',
    'Released_Year': 1994,
    'Certificate': 'A',
    'Runtime': '142 min',
    'Genre': 'Drama',
    'Overview': 'Two imprisoned men bond over a number of years, finding solace and eventual redemption through acts of common decency.',
    'Meta_score': 80.0,
    'Director': 'Frank Darabont',
    'Star1': 'Tim Robbins',
    'Star2': 'Morgan Freeman',
    'Star3': 'Bob Gunton',
    'Star4': 'William Sadler',
    'No_of_Votes': 2343110,
    'Gross': '28,341,469'
}
# Qual seria a nota do IMDB?
#%%
# Transformações
df_filme = pd.DataFrame([filme])
df_filme["Overview_Length"] = df_filme["Overview"].apply(lambda x: len(str(x).split()))
df_filme["No_of_Votes_log"] = np.log1p(df_filme["No_of_Votes"])
df_filme["Gross_log"] = np.log1p(df_filme["Gross"].str.replace(",", "").astype(float))
df_filme["Runtime"] = df_filme["Runtime"].str.replace(" min","").astype(float)

# Seleção de features
X_novo = df_filme[["Meta_score", "No_of_Votes_log", "Runtime", "Gross_log", "Overview_Length", "Genre", "Released_Year"]]
# Previsão
nota_prevista = model.predict(X_novo)[0]
print(f"Nota prevista do IMDB para {filme['Series_Title']}: {nota_prevista:.2f}")
# %%
# Salvar modelo
with open("../models/imdb_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Modelo salvo em models/imdb_model.pkl")