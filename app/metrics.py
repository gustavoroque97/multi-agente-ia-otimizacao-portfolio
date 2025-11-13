import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from app.markowitz import markowitz_opt

# ===============================================================
# MÉTRICAS
# ===============================================================

def daily_returns(prices):
    return prices.pct_change()[1:]

def annualized_volatility(daily_ret, trading_days=252):
    return daily_ret.std() * np.sqrt(trading_days)

def annualized_mean_return(daily_ret, trading_days=252):
    return daily_ret.mean() * trading_days

def cagr(prices):
    days = (prices.index[-1] - prices.index[0]).days
    years = days / 365.25
    return (prices.iloc[-1] / prices.iloc[0])**(1/years) - 1 if years > 0 else np.nan

def max_drawdown(prices):
    cum_max = prices.cummax()
    drawdowns = (prices - cum_max) / cum_max
    return drawdowns.min()

def avg_drawdown(prices):
    dd = (prices / prices.cummax()) - 1
    negatives = dd < 0
    groups = (negatives.astype(int).diff() != 0).cumsum()
    avg_dds = []
    for _, grp in dd.groupby(groups):
        if (grp < 0).any():
            avg_dds.append(grp.min())
    return np.mean(avg_dds) if avg_dds else 0.0

def calmar_ratio(prices):
    ann_ret = cagr(prices)
    mdd = max_drawdown(prices)
    return ann_ret / abs(mdd) if mdd != 0 else np.nan

def sortino_ratio(daily_ret, required_return=0.0, trading_days=252):
    rr_daily = (1 + required_return)**(1/trading_days) - 1
    downside = daily_ret[daily_ret < rr_daily] - rr_daily
    if downside.size == 0:
        return np.nan
    dd = np.sqrt((downside**2).mean()) * np.sqrt(trading_days)
    ann_ret = annualized_mean_return(daily_ret, trading_days)
    return (ann_ret - required_return) / dd if dd != 0 else np.nan

def compute_metrics(price_df):
    metrics = {}
    for col in price_df.columns:
        p = price_df[col].dropna()
        dr = daily_returns(p)
        metrics[col] = {
            "ann_vol": annualized_volatility(dr),
            "ann_mean_ret": annualized_mean_return(dr),
            "cagr": cagr(p),
            "max_drawdown": max_drawdown(p),
            "avg_drawdown": avg_drawdown(p),
            "calmar": calmar_ratio(p),
            "sortino": sortino_ratio(dr)
        }
    return pd.DataFrame(metrics).T

def compare_portfolios(returns: pd.DataFrame, alloc_gpt: dict, tickers: list, start: str, end: str):
    """
    Compara a alocação sugerida pelo GPT com uma alocação igualitária.
    Calcula métricas e plota gráfico de performance acumulada.
    
    Parâmetros:
    - returns: DataFrame com retornos diários (prices.pct_change().dropna())
    - alloc_gpt: dict com pesos da carteira sugerida pelo GPT
    - tickers: lista de ativos
    - start, end: datas de início e fim (strings)
    """
    # ===============================================================
    # Cálculo dos retornos acumulados
    # ===============================================================

    # Carteira GPT
    alloc_gpt_series = pd.Series(alloc_gpt).reindex(returns.columns).fillna(0)
    portfolio_gpt = (returns * alloc_gpt_series).sum(axis=1)
    cr_gpt = (1 + portfolio_gpt).cumprod()

    # Carteira Markowitz
    _, cr_markowitz = markowitz_opt(returns)

    # Carteira Equal Weight
    alloc_equal = {t: 1/len(tickers) for t in tickers}
    alloc_equal_series = pd.Series(alloc_equal).reindex(returns.columns).fillna(0)
    portfolio_equal = (returns * alloc_equal_series).sum(axis=1)
    cr_equal = (1 + portfolio_equal).cumprod()

    # ===============================================================
    # Métricas comparativas
    # ===============================================================
    def compute_portfolio_metrics(cum_returns):
        dr = cum_returns.pct_change().dropna()
        return {
            "CAGR": cagr(cum_returns),
            "Volatilidade": annualized_volatility(dr),
            "Retorno Anualizado": annualized_mean_return(dr),
            "Sharpe": (annualized_mean_return(dr)) / annualized_volatility(dr),
            "Sortino": sortino_ratio(dr),
            "Max Drawdown": max_drawdown(cum_returns),
            "Avg Drawdown": avg_drawdown(cum_returns),
            "Calmar": calmar_ratio(cum_returns)
        }

    metrics = {
        "GPT Portfolio": compute_portfolio_metrics(cr_gpt),
        "Markowitz": compute_portfolio_metrics(cr_markowitz),
        "Equal Weights": compute_portfolio_metrics(cr_equal)
    }

    metrics_df = pd.DataFrame(metrics).round(4)
    print(metrics_df)

    # ===============================================================
    # Gráfico
    # ===============================================================
    plt.figure(figsize=(10, 6))
    plt.plot(cr_gpt, label="GPT Portfolio", linewidth=2)
    plt.plot(cr_markowitz, label="Markowitz", linewidth=2)
    plt.plot(cr_equal, label="Equal Weights", linewidth=2)
    plt.title(f"Comparação de Performance: GPT vs Benchmarks\n({start} a {end})")
    plt.xlabel("Data")
    plt.ylabel("Crescimento acumulado (R$ 1 inicial)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show()
