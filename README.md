# Multi-Agente IA para Otimização de Portfólio

Este projeto utiliza Inteligência Artificial (GPT) para recomendar e otimizar portfólios de ações da Bolsa Brasileira (B3), comparando os resultados com benchmarks tradicionais, como o modelo de Markowitz e uma alocação igualitária.

O pipeline realiza as seguintes etapas:
1. Entrada de tickers e período histórico.
2. Download de dados de preços via `yfinance`.
3. Cálculo de métricas financeiras (CAGR, volatilidade, drawdowns, Sharpe, Sortino, Calmar).
4. Recomendação de portfólio e alocação de pesos usando GPT.
5. Comparação do portfólio sugerido com benchmarks.

---

## Gráfico de Performance

![Comparação de Performance](output.png)

O gráfico mostra o crescimento acumulado de R$ 1 inicial, comparando o portfólio sugerido pelo GPT com o modelo de Markowitz e alocação igualitária, entre 01/01/2020 e 31/12/2024.

---

## Tabela de Métricas Comparativas

| Métrica               | GPT Portfolio | Markowitz | Equal Weights |
|----------------------|---------------|-----------|---------------|
| CAGR                  | 0.3125        | 0.3067    | 0.0118        |
| Volatilidade          | 0.3103        | 0.3022    | 0.0114        |
| Retorno Anualizado    | 0.3249        | 0.3177    | 0.0119        |
| Sharpe                | 1.0470        | 1.0515    | 1.0468        |
| Sortino               | 0.9756        | 0.9917    | 0.9851        |
| Max Drawdown          | -0.5131       | -0.4930   | -0.0226       |
| Avg Drawdown          | -0.0417       | -0.0376   | -0.0014       |
| Calmar                | 0.6092        | 0.6221    | 0.5207        |

---

## Como usar

1. Instale dependências usando poetry:

```bash
poetry install
```

2. Crie um arquivo .env na raiz do projeto com sua chave de API OpenAI:

OPENAI_API_KEY=your_api_key_here

3. Execute o pipeline:

```python
from app.pipeline import run_trading_graph

final_state = run_trading_graph(
    tickers=["VALE3.SA", "PETR4.SA", "ITUB4.SA", "BBDC4.SA"],
    start="2020-01-01",
    end="2024-12-31"
)

print(final_state["metrics_df"])
print(final_state["allocation"])
```

## Estrutura do projeto
```
├── app/
│   ├── __init__.py           # Inicialização
│   ├── download_data.py      # Função para baixar dados
│   ├── get_tickers.py        # Função para obter tickers do Índice Ibovespa
│   ├── markowitz.py          # Fubnçaõ de otimização de portfólio Markowitz
│   ├── metrics.py            # Cálculo de métricas e comparação
│   └── nodes.py              # Criação e função de execução do grafo multi-agentes
├── notebooks/
│   ├── __init__.py           # Inicialização
│   └── test.py               # Notebook executando o teste do grafo multi-agentes
├── src/
│   ├── __init__.py           # Inicialização
│   └── utils.py              # Funções extras
├── .env                      # Variáveis de ambiente (não versionar)
├── .gitignore                # .gitignore
├── output.png                # Imagem gerada pelo grafo - comparação dos portfólios
├── pyproject.toml            # Configuração do Poetry
├── poetry.lock               # Dependências travadas pelo Poetry
└── README.md                 # Este arquivo
```
