import requests
import pandas as pd
from bs4 import BeautifulSoup

def get_ibov_tickers_from_statusinvest():
    url = "https://statusinvest.com.br/indices/ibovespa"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    }
    r = requests.get(url, headers=headers)
    r.raise_for_status()

    soup = BeautifulSoup(r.text, "html.parser")

    # A página exibe os tickers dentro de elementos com classe .ticker (como você mencionou)
    tickers = []
    for elem in soup.select(".main-list .ticker"):
        t = elem.get_text(strip=True)
        # Alguns podem ter espaço ou texto adicional — limpar
        if t:
            tickers.append(t + ".SA")  # se quiser no formato Yahoo Finance

    tickers = list(dict.fromkeys(tickers))  # remove duplicados preservando ordem
    return tickers