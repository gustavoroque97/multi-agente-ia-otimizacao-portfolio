import os
import sys
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime
from typing import List, Optional

sys.path.append(os.path.abspath(os.path.join(os.getcwd(), "..")))

from src.utils import validate_date

def fetch_data(tickers: List[str], start: str, end: Optional[str] = None) -> pd.DataFrame:
    if start is None:
        raise ValueError("O parâmetro 'start' é obrigatório.")
    
    validate_date(start, "start")

    if end is None:
        end = datetime.today().strftime("%Y-%m-%d")
    else:
        validate_date(end, "end")

    if start >= end:
        raise ValueError(f"A data inicial ({start}) deve ser anterior à data final ({end.strftime('%Y-%m-%d')}).")
    
    df = yf.download(tickers, start=start, end=end, progress=False)["Close"]

    df = df.dropna(how="all", axis=1)

    if df.empty:
        raise ValueError("Nenhum dado retornado. Verifique os tickers ou intervalo de datas.")
    
    return df