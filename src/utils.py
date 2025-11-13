from datetime import datetime

def validate_date(date_str: str, field_name):
    try:
            datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        raise ValueError(
            f"Erro: '{field_name}' deve estar no formato YYYY-MM-DD. "
            f"Valor recebido: {date_str}"
        )