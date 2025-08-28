# Desafio Cientista de Dados - Análise de Filmes e Previsão de Nota IMDB

## Descrição do Projeto
Este projeto realiza uma análise exploratória detalhada de um conjunto de filmes, gerando gráficos e insights sobre notas IMDB, bilheteria, gêneros e críticas. Além disso, implementa um modelo preditivo de regressão (Random Forest) para estimar a nota do IMDB de um filme com base em suas características.

O projeto inclui:
- Limpeza e transformação de dados.
- Estatísticas descritivas e visualizações.
- Análise de bilheteria e notas por gênero.
- Extração de features do resumo (`Overview`) e previsão de gênero.
- Modelo de regressão Random Forest para prever nota IMDB.
- Geração de relatório PDF com todos os gráficos e análises.
- Pipeline pronto para salvar e carregar o modelo.

## Instalação

1. Clone o repositório:
```bash
git clone https://github.com/nobremariana/LH_CD_MARIANA_NOBRE.git
cd LH_CD_MARIANA_NOBRE

2. Crie um ambiente virtual (opcional, mas recomendado):

python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

3. Instale as dependências:

pip install -r requirements.txt

4. Abra o projeto no VSCode (ou outro editor compatível com Jupyter).

Certifique-se de ter a extensão Jupyter instalada.

Abra o arquivo src/EDA_e_Modelagem.py.

Clique em “Run Cell” acima de cada (#%%) para executar as células interativas.
