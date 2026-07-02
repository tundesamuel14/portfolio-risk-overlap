"""
Summarizes a company's Risk Factors text into a short list of
plain-language risk themes, e.g. "chip supply dependency" instead of
a full paragraph of legal boilerplate.

Every quote the LLM claims is verified against the real source text
before being kept -- this is the actual "hallucination-free" guarantee
for the project, not just a prompt instruction hoping the model behaves.
"""

import re
from llm_client import chat

SYSTEM_PROMPT = """You are a financial analyst assistant. You read companies'
risk disclosures and extract the concrete, specific risk themes -- not vague
boilerplate. You always respond in the exact format requested."""

EXTRACTION_PROMPT_TEMPLATE = """Below is the Risk Factors section from {ticker}'s
annual report (10-K).

Identify the 5-8 most specific, concrete risk themes described. Ignore generic
boilerplate that could apply to any company (e.g. "we face competition",
"economic conditions could harm us"). Focus on themes specific to THIS company:
named dependencies (specific suppliers, customers, commodities, regions,
technologies, regulations).

For each theme, give:
- A short plain-language label (3-6 words)
- A quote that is COPIED EXACTLY, word for word, from the text below. Do not
  paraphrase, shorten awkwardly, or combine phrases from different sentences.
  The quote must be a real, continuous span of at least 8 words that a
  reader could find by searching the original text.

Respond ONLY in this exact format, one theme per line, nothing else:
LABEL | QUOTE

Risk Factors text for {ticker}:
---
{risk_text}
---
"""


def _normalize(text: str) -> str:
    """Lowercase + collapse whitespace, so minor spacing/line-break
    differences don't cause a false verification failure."""
    return re.sub(r"\s+", " ", text).strip().lower()


def _quote_is_verified(quote: str, source_text: str) -> bool:
    """
    Checks whether `quote` is a real, exact (whitespace-insensitive)
    substring of `source_text`. If not, the LLM invented or paraphrased
    it, and it gets dropped rather than trusted.
    """
    return _normalize(quote) in _normalize(source_text)


def extract_themes(ticker: str, risk_text: str, verbose: bool = True) -> list[dict]:
    """
    Returns a list of {"label": ..., "quote": ...} dicts describing
    this company's specific risk themes. Only themes whose quote is
    independently verified against the real source text are returned.
    """
    prompt = EXTRACTION_PROMPT_TEMPLATE.format(ticker=ticker, risk_text=risk_text)
    raw_response = chat(prompt, system=SYSTEM_PROMPT)

    themes = []
    dropped = []
    for line in raw_response.strip().split("\n"):
        line = line.strip()
        if "|" not in line:
            continue
        label, _, quote = line.partition("|")
        label = label.strip().strip("-").strip()
        quote = quote.strip().strip('"')

        if _quote_is_verified(quote, risk_text):
            themes.append({"label": label, "quote": quote})
        else:
            dropped.append({"label": label, "quote": quote})

    if dropped and verbose:
        print(f"[{ticker}] Dropped {len(dropped)} unverified theme(s) "
              f"(quote didn't match source text exactly):")
        for d in dropped:
            print(f"  - {d['label']}: \"{d['quote']}\"")

    if not themes:
        raise ValueError(
            f"No verified themes survived for {ticker} -- every quote the "
            f"LLM produced failed to match the source text. Raw response was:\n{raw_response}"
        )

    return themes


if __name__ == "__main__":
    # Quick manual test: python src/theme_extractor.py
    from dotenv import load_dotenv
    load_dotenv()

    from edgar_fetch import get_latest_10k_text
    from risk_extractor import get_risk_factors_text

    filing = get_latest_10k_text("AAPL")
    risk_text = get_risk_factors_text(filing["raw_html"])
    themes = extract_themes("AAPL", risk_text)

    for t in themes:
        print(f"- {t['label']}: \"{t['quote']}\"")
