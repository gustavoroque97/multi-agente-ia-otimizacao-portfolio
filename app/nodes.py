import os
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime
from langgraph.graph import StateGraph
from langgraph.graph.message import add_messages
from typing import TypedDict, Annotated, List
from openai import OpenAI
from app.download_data import fetch_data
from app.metrics import compute_metrics
from app.metrics import compare_portfolios
from dotenv import load_dotenv
import re, json

load_dotenv()

class State(TypedDict):
    messages: Annotated[list, add_messages]
    tickers: list
    start: str
    end: str
    price_df: pd.DataFrame
    metrics_df: pd.DataFrame
    portfolio: dict
    allocation: dict

def node_get_input(state: State) -> State:
    if not state.get("tickers"):
        raise ValueError("Tickers não definidos no estado inicial.")
    if not state.get("start") or not state.get("end"):
        raise ValueError("Datas 'start' e 'end' são obrigatórias.")

    print(f"🟢 Entrada recebida: {state['tickers']} ({state['start']} → {state['end']})")
    return state

def node_fetch_data(state: State) -> State:
    df = fetch_data(state["tickers"], start=state["start"], end=state["end"])
    state["price_df"] = df
    return state

def node_compute_metrics(state: State) -> State:
    metrics = compute_metrics(state["price_df"])
    state["metrics_df"] = metrics
    return state

def node_recommend_portfolio(state: State) -> State:
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    
    # prepara o prompt
    prompt = f"""
    Você é um consultor financeiro quantitativo especializado em recomendação ótima de portfólio.

    Abaixo estão as métricas calculadas para um conjunto de ativos da bolsa brasileira (B3):

    {state["metrics_df"].to_markdown()}

    Suas tarefas são:
    1. Analisar as métricas de cada ativo: retorno anualizado, volatilidade, drawdown, calmar e sortino ratio.
    2. Selecionar um subconjunto de ativos que maximize o retorno ajustado ao risco.
    3. Justificar implicitamente suas escolhas priorizando:
       - Maior Sortino Ratio
       - Menor volatilidade
       - Menor drawdown
       - Maior Calmar Ratio
       - Retorno consistente

    Retorne **apenas um JSON válido** (sem explicações ou texto adicional) com a estrutura abaixo:

    ```json
    {{
        "ativos": [
            "VALE3.SA",
            "PETR4.SA",
            "ITUB4.SA"
        ]
    }}
    ```

    Certifique-se de:
    - Incluir no mínimo um ativo.
    - Não adicionar nenhum comentário, texto, explicação ou formatação adicional fora do JSON.
    """

    response = client.responses.create(
        model="gpt-4o-mini",
        input=prompt,
        temperature=0.3,
    )

    text = response.output_text.strip()
    # tenta extrair JSON dentro de blocos markdown ```json ... ```
    match = re.search(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL)
    if not match:
        # se não achar bloco markdown, tenta pegar o primeiro { ... }
        match = re.search(r"(\{.*\})", text, re.DOTALL)

    if match:
        try:
            portfolio_json  = json.loads(match.group(1))
            portfolio = portfolio_json.get("ativos", [])
        except Exception as e:
            portfolio = []
            portfolio = {"error": f"Falha ao decodificar JSON: {e}", "raw": text}
    else:
        portfolio = []
        portfolio = {"error": "JSON não encontrado na resposta", "raw": text}

    state["portfolio"] = portfolio
    state["messages"].append({"role": "assistant", "content": f"Portfólio proposto: {portfolio}"})
    return state

def node_recommend_weights(state: State):
    # Filtrando apenas ações recomendadas
    state["price_df"] = state["price_df"][list(state["portfolio"])]
    state["metrics_df"] = state["metrics_df"].loc[state["metrics_df"].index.intersection(state["portfolio"])]

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    
    # prepara o prompt
    prompt = f"""
    Você é um **consultor financeiro quantitativo especializado em otimização de portfólios**.  
    A seguir estão as métricas calculadas para um conjunto de ações da bolsa brasileira (B3):

    {state["metrics_df"].to_markdown()}

    Com base nesses dados, sua tarefa é **definir os pesos ideais de alocação** entre os ativos,
    buscando **maximizar o retorno ajustado ao risco**.

    ### Critérios de decisão
    - Priorize **alto Sortino Ratio** (melhor retorno ajustado à volatilidade negativa)
    - Prefira **baixo Drawdown** e **baixa Volatilidade**
    - Dê preferência a **alto Calmar Ratio**
    - Considere também **retorno anualizado consistente**
    - É permitido atribuir **pesos diferentes** (não necessariamente iguais)
    - Você **pode excluir ativos** que prejudiquem a eficiência da carteira (peso 0)

    ### Regras de resposta
    - Retorne **somente um JSON válido**, sem comentários, explicações ou texto extra.
    - Os pesos devem ser **positivos** e **somar exatamente 1.0**.
    - O formato esperado é:

    ```json
    {{
    "VALE3.SA": 0.35,
    "PETR4.SA": 0.25,
    "ITUB4.SA": 0.20,
    "WEGE3.SA": 0.20
    }}"""

    response = client.responses.create(
        model="gpt-4o-mini",
        input=prompt,
        temperature=0.3,
    )

    text = response.output_text.strip()
    # tenta extrair JSON dentro de blocos markdown ```json ... ```
    match = re.search(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL)
    if not match:
        # se não achar bloco markdown, tenta pegar o primeiro { ... }
        match = re.search(r"(\{.*\})", text, re.DOTALL)

    if match:
        try:
            allocation = json.loads(match.group(1))
        except Exception as e:
            allocation = {"error": f"Falha ao decodificar JSON: {e}", "raw": text}
    else:
        allocation = {"error": "JSON não encontrado na resposta", "raw": text}

    state["allocation"] = allocation
    state["messages"].append({"role": "assistant", "content": f"Alocação proposta: {allocation}"})
    return state

def node_validate_allocation(state: State):
    total = sum(state["allocation"].values())
    
    if total != 1:
        state["allocation"] = {k: v / total for k, v in state["allocation"].items()}
    
    state["messages"].append({
        "role": "assistant",
        "content": f"✅ Alocação validada e normalizada: {state["allocation"]}"
    })

    return state

def node_compare_portfolios(state: State):
    """
    Compara o portfólio sugerido pelo GPT com uma alocação igualitária.
    Usa os preços armazenados no estado e a alocação sugerida.
    """
    print("📊 Comparando portfólios (GPT vs Equal Weights)...")

    if not isinstance(state.get("allocation"), dict):
        raise ValueError("⚠️ Alocação inválida ou ausente em state['allocation'].")

    if "price_df" not in state or state["price_df"] is None:
        raise ValueError("⚠️ Dados de preços ausentes em state['price_df'].")

    # --- prepara dados ---
    returns = state["price_df"].pct_change()[1:].dropna(axis=1, how='any')
    alloc_gpt = state["allocation"]
    tickers = state["tickers"]
    start = state["start"]
    end = state["end"]

    # --- executa comparação ---
    compare_portfolios(returns, alloc_gpt, tickers, start, end)

def node_end(state: State) -> State:
    return state

# ===============================================================
# CONSTRUIR E EXECUTAR GRAFO
# ===============================================================

def run_trading_graph(
    tickers: List[str],
    start: str,
    end: str,
    messages: list | None = None
) -> State:
    """
    Executa o grafo de trading (download → métricas → recomendação).
    Retorna o estado final com os resultados.
    """
    # cria o estado inicial
    state: State = {
        "messages": messages or [],
        "tickers": tickers,
        "start": start,
        "end": end
    }

    # define o grafo
    graph = StateGraph(State)
    graph.add_node("get_input", node_get_input)
    graph.add_node("fetch_data", node_fetch_data)
    graph.add_node("compute_metrics", node_compute_metrics)
    graph.add_node("portfolio", node_recommend_portfolio)
    graph.add_node("weights", node_recommend_weights)
    graph.add_node("allocation", node_validate_allocation)
    graph.add_node("compare_portfolios", node_compare_portfolios)
    graph.add_node("end", node_end)

    graph.add_edge("get_input", "fetch_data")
    graph.add_edge("fetch_data", "compute_metrics")
    graph.add_edge("compute_metrics", "portfolio")
    graph.add_edge("portfolio", "weights")
    graph.add_edge("weights", "allocation")
    graph.add_edge("allocation", "compare_portfolios")
    graph.add_edge("compare_portfolios", "end")

    graph.set_entry_point("get_input")

    # compila e executa
    runnable = graph.compile()
    final_state = runnable.invoke(state)

    return final_state

# if __name__ == "__main__":
#     print("Executando pipeline LangGraph...\n")

#     final_state = run_trading_graph(
#         tickers=["VALE3.SA", "PETR4.SA", "ITUB4.SA", "BBDC4.SA"],
#         start="2020-01-01",
#         end="2024-12-31"
#     )

#     print("\n=== Métricas Calculadas ===")
#     print(final_state["metrics_df"].round(4))
#     print("\n=== Alocação Sugerida (via OpenAI) ===")
#     print(final_state["allocation"])