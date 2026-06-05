"""Token-to-USD pricing estimator for operational cost tracking."""

# Approximate USD per 1,000,000 tokens (prompt, completion)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "text-embedding-3-small": (0.02, 0.0),
    "text-embedding-3-large": (0.13, 0.0),
}


def estimate_cost_usd(model_name: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate USD cost for a model invocation based on token counts.

    Local models (e.g., Ollama) default to $0.00.
    """
    rates = MODEL_PRICING_PER_1M.get(model_name)
    if rates is None:
        # Match by prefix for versioned model snapshots
        for known, known_rates in MODEL_PRICING_PER_1M.items():
            if model_name.startswith(known):
                rates = known_rates
                break
    if rates is None:
        return 0.0

    prompt_rate, completion_rate = rates
    cost = (prompt_tokens * prompt_rate + completion_tokens * completion_rate) / 1_000_000
    return round(cost, 8)
