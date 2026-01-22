# Layer3_Portfolio_Generation/portfolio_selector.py

def choose_portfolio_by_risk(perf_df, risk_tolerance: float):
    vols = perf_df["Annual Vol"].sort_values()
    portfolios = vols.index.tolist()
    idx = int(risk_tolerance * (len(portfolios) - 1))
    return portfolios[idx]
