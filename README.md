# Teste IMDB — Análise de Sentimento

Classificação binária de sentimento (positivo/negativo) em reviews de filmes do IMDb.

## Estrutura

```
├── solucao_notebook.ipynb     # Notebook principal
├── utils.py                   # Funções de pré-processamento e plots
├── requirements.txt           # Dependências
├── IMDB Dataset.csv           # Dataset (50k reviews)
├── Relatorio - Desafio        # Relatório do projeto
└── README.md
```

## Como rodar

1. Clone o repositório:
```bash
git clone <url-do-repositorio>
cd teste_first_imdb

```

2. Instale as dependências:
```bash
pip install -r requirements.txt
```

3. Execute o notebook:
```bash
jupyter notebook solucao_notebook.ipynb
```

## Dataset

O dataset `IMDB Dataset.csv` está incluído no repositório. Contém 50.000 reviews de filmes com duas colunas:
- `review` — texto da avaliação
- `sentiment` — positivo ou negativo
