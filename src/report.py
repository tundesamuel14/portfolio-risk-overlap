"""
Combines theme matches + price correlation into a readable markdown report,
with the "hidden risk" cases (shared theme, low price correlation) called
out first since those are the most useful finding.
"""

LOW_CORRELATION_THRESHOLD = 0.35


def build_report(matches: list[dict], corr_matrix) -> str:
    """
    matches: output of theme_compare.compare_themes()
    corr_matrix: output of price_correlation.get_price_correlation()
    Returns a markdown-formatted report string.
    """
    from price_correlation import get_pair_correlation

    if not matches:
        return "## Hidden Risk Overlap Report\n\nNo shared risk themes found across these holdings."

    enriched = []
    for m in matches:
        a, b = m["company_a"], m["company_b"]
        try:
            corr = get_pair_correlation(corr_matrix, a, b)
        except KeyError:
            corr = None
        enriched.append({**m, "price_correlation": corr})

    hidden = [
        m for m in enriched
        if m["price_correlation"] is not None and m["price_correlation"] < LOW_CORRELATION_THRESHOLD
    ]
    confirmed = [m for m in enriched if m not in hidden]

    lines = ["## Hidden Risk Overlap Report\n"]

    if hidden:
        lines.append("### 🔍 Hidden risks (shared exposure, low price correlation)\n")
        lines.append("These pairs share a real risk but don't yet move together in price "
                      "-- worth a closer look.\n")
        for m in hidden:
            lines.append(_format_match(m))

    if confirmed:
        lines.append("\n### Already-priced-in overlaps (shared exposure, high price correlation)\n")
        for m in confirmed:
            lines.append(_format_match(m))

    return "\n".join(lines)


def _format_match(m: dict) -> str:
    corr_str = f"{m['price_correlation']}" if m["price_correlation"] is not None else "N/A"
    return (
        f"\n**{m['company_a']} <-> {m['company_b']}** "
        f"(match strength: {m['strength']}, price correlation: {corr_str})\n"
        f"Shared risk: {m['shared_risk']}\n"
        f"- {m['company_a']} 10-K: \"{m['quote_a']}\"\n"
        f"- {m['company_b']} 10-K: \"{m['quote_b']}\"\n"
    )
