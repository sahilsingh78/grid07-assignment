from langchain_core.tools import tool


@tool
def mock_searxng_search(query: str) -> list[str]:
    """mock search, returns hardcoded headlines based on keywords"""
    q = query.lower()

    if "ai" in q or "openai" in q or "model" in q or "llm" in q:
        return [
            "OpenAI's new model outperforms GPT-4 on coding benchmarks",
            "Tech companies race to integrate AI into core workflows",
            "Junior developer roles declining as AI tools take over routine tasks"
        ]

    if "crypto" in q or "bitcoin" in q or "web3" in q:
        return [
            "Bitcoin hits new all-time high amid regulatory ETF approvals",
            "Crypto market cap crosses $3 trillion again",
            "Ethereum staking yields up as validators increase"
        ]

    if "market" in q or "stock" in q or "fed" in q or "rate" in q:
        return [
            "Fed signals two more rate cuts possible in 2025",
            "S&P 500 rallies on strong earnings from big tech",
            "Hedge funds rotate into value plays amid growth stock correction"
        ]

    if "climate" in q or "ev" in q or "energy" in q:
        return [
            "EV sales hit record high despite battery supply chain concerns",
            "Solar installations outpace natural gas for second consecutive year"
        ]

    # fallback
    return [
        "Markets remain volatile amid global uncertainty",
        "Tech sector sees mixed signals heading into Q3"
    ]