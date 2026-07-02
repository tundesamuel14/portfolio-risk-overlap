"""
Compares risk themes across companies to find shared exposures --
even when each company describes the risk in different words.

This is the core "explainable" part of the project: every match must
quote the original phrase from each company, and be rated by strength,
so the output stays honest instead of over-claiming vague connections.

To avoid a second point where the model could invent/paraphrase a quote,
this step requires the LLM to reuse quotes VERBATIM from the already
source-verified theme list (see theme_extractor.py), and independently
re-checks that afterward -- it can't introduce new unverified text here.

There's also a SECOND, narrower verification pass (see _passes_same_side_check
below): asking the model to both generate a list of matches AND judge whether
each one is genuinely "same side of the relationship" in a single big prompt
turned out to be unreliable in testing -- it kept pairing a company's OWN
supplier risk with a different company's customer-defection risk, just
because both mention "a small number of" counterparties. Isolating that one
judgment into its own focused yes/no question, asked separately per
candidate match, catches what the combined prompt missed.
"""

import json
from llm_client import chat

SYSTEM_PROMPT = """You are a financial analyst assistant. You compare risk
disclosures across companies and identify genuinely shared underlying risks,
even when the wording differs. You are conservative: you only report a match
if the underlying risk is truly the same (e.g. dependency on the same type of
supplier, exposure to the same commodity, the same regulatory area) -- not
just because both mention "supply chain" or "competition" in a generic sense.
You always respond with valid JSON and nothing else."""

COMPARISON_PROMPT_TEMPLATE = """Below are risk themes for {n} companies, each
extracted from their own annual report (10-K). Each theme already has a
verified quote attached.

Find pairs of DIFFERENT companies that share a genuinely similar underlying
risk, even if the wording is different. company_a and company_b must always
be two DIFFERENT tickers -- never compare a company's themes against its own
other themes.

Look for real topical overlap (same commodity, same region, same regulation,
same type of counterparty). Don't worry about being perfectly precise here --
every candidate you produce will go through a second, stricter check
afterward, so it's fine to include a plausible candidate even if you're not
fully certain.

CRITICAL: for quote_a and quote_b, you must copy the quote EXACTLY, character
for character, from the lists below. Do not paraphrase, shorten, merge, or
alter them in any way -- copy-paste the existing quote text only. If you
cannot find a strong enough match using the EXACT quotes given, do not
invent a new one -- skip that pairing instead. If no two DIFFERENT companies
share a real risk, return an empty array -- do not force a match by
comparing a company against itself.

Rate the match strength as "strong", "moderate", or "weak". Only include a
match if it is "strong" or "moderate" -- do not include "weak" matches at
all, leave them out entirely.

Respond ONLY with a JSON array, no other text, in this exact format:
[
  {{
    "company_a": "TICKER",
    "company_b": "A DIFFERENT TICKER",
    "shared_risk": "plain language description",
    "quote_a": "quote copied exactly from company A's list below",
    "quote_b": "quote copied exactly from company B's list below",
    "strength": "strong" | "moderate"
  }}
]

If there are no meaningful matches, respond with an empty array: []

Company risk themes:
---
{themes_block}
---
"""

SAME_SIDE_SYSTEM_PROMPT = """You are a careful financial analyst. You answer
with exactly one word: YES or NO. Nothing else."""

SAME_SIDE_CHECK_TEMPLATE = """Two companies each describe a business risk below.

Company A's risk: "{quote_a}"
Company B's risk: "{quote_b}"

Question: if the underlying real-world event described actually happened,
would it hit BOTH companies from the SAME side of the same relationship?

Example where the answer is YES: both companies say they depend on suppliers
based in the same region -- a disruption there would hurt both of them the
same way, from the same side (both are buyers depending on that region).

Example where the answer is still YES, even though the mechanics differ:
Company A says it is spending heavily to BUILD its own infrastructure for a
resource (e.g. AI compute). Company B says it is spending heavily to LEASE
that same kind of infrastructure from third parties. Owning vs. leasing is a
different mechanism, but both companies are still BUYERS facing rising costs
from the same underlying scarcity or price pressure -- that is the same side.
Don't let a difference in HOW a company acquires something (build vs. buy vs.
lease) override the fact that both are paying more for the same underlying
thing. The correct answer here is YES.

Example where the answer is NO, even though the topic sounds similar:
Company A worries about ITS OWN suppliers being limited in number.
Company B worries about ITS OWN customers building alternatives instead of
buying from Company B. Company A is a buyer worried about supply. Company B
is a seller worried about demand. These are opposite sides of a relationship,
NOT the same risk -- even though both mention "a small number of" some
counterparty. The correct answer here is NO.

Answer with EXACTLY one word, nothing else: YES or NO.
"""


def _normalize(text: str) -> str:
    import re
    return re.sub(r"\s+", " ", text).strip().lower()


def _format_themes_block(themes_by_ticker: dict) -> str:
    lines = []
    for ticker, themes in themes_by_ticker.items():
        lines.append(f"{ticker}:")
        for t in themes:
            lines.append(f'  - {t["label"]}: "{t["quote"]}"')
    return "\n".join(lines)


def _quote_exists_in_ticker_themes(quote: str, ticker: str, themes_by_ticker: dict) -> bool:
    """Confirms a claimed quote actually came from that ticker's verified
    theme list, rather than trusting the LLM copied it correctly."""
    ticker_quotes = [t["quote"] for t in themes_by_ticker.get(ticker, [])]
    return any(_normalize(quote) == _normalize(q) for q in ticker_quotes)


def _passes_same_side_check(quote_a: str, quote_b: str) -> bool:
    """
    The second, focused verification pass. Asks ONE narrow yes/no question
    in isolation, rather than trusting the same judgment made inside the
    big multi-match generation call -- isolating a single judgment tends
    to be more reliable than embedding it among many other instructions.
    """
    prompt = SAME_SIDE_CHECK_TEMPLATE.format(quote_a=quote_a, quote_b=quote_b)
    response = chat(prompt, system=SAME_SIDE_SYSTEM_PROMPT, temperature=0.0)
    return response.strip().upper().startswith("YES")


def compare_themes(themes_by_ticker: dict, verbose: bool = True) -> list[dict]:
    """
    themes_by_ticker: {"AAPL": [{"label":..., "quote":...}, ...], "MSFT": [...]}
    Returns a list of match dicts. Each match must pass THREE independent
    checks before being included: (1) not a self-comparison, (2) both
    quotes verified against the real source theme lists, (3) passes the
    focused same-side-of-relationship check.
    """
    themes_block = _format_themes_block(themes_by_ticker)
    prompt = COMPARISON_PROMPT_TEMPLATE.format(
        n=len(themes_by_ticker), themes_block=themes_block
    )

    raw_response = chat(prompt, system=SYSTEM_PROMPT, temperature=0.1)

    # Models sometimes wrap JSON in markdown fences despite instructions --
    # strip those defensively before parsing.
    cleaned = raw_response.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("```")[1]
        if cleaned.startswith("json"):
            cleaned = cleaned[4:]
    cleaned = cleaned.strip()

    try:
        raw_matches = json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Could not parse LLM response as JSON: {e}\nRaw response:\n{raw_response}"
        )

    verified_matches = []
    dropped = []
    for m in raw_matches:
        if m.get("company_a") == m.get("company_b"):
            dropped.append({**m, "_reason": "self-comparison (company_a == company_b)"})
            continue

        a_ok = _quote_exists_in_ticker_themes(m.get("quote_a", ""), m.get("company_a", ""), themes_by_ticker)
        b_ok = _quote_exists_in_ticker_themes(m.get("quote_b", ""), m.get("company_b", ""), themes_by_ticker)
        if not (a_ok and b_ok):
            dropped.append({**m, "_reason": "unverified quote"})
            continue

        if not _passes_same_side_check(m.get("quote_a", ""), m.get("quote_b", "")):
            dropped.append({**m, "_reason": "failed same-side-of-relationship check"})
            continue

        verified_matches.append(m)

    if dropped and verbose:
        print(f"Dropped {len(dropped)} match(es):")
        for d in dropped:
            print(f"  - {d.get('company_a')} <-> {d.get('company_b')}: "
                  f"{d.get('shared_risk')} ({d.get('_reason')})")
            print(f"      A: \"{d.get('quote_a')}\"")
            print(f"      B: \"{d.get('quote_b')}\"")

    return verified_matches


if __name__ == "__main__":
    # Quick manual test: python src/theme_compare.py
    from dotenv import load_dotenv
    load_dotenv()

    # Fake example data to sanity-check the comparison logic without
    # burning API calls on the full pipeline
    example_themes = {
        "AAPL": [
            {"label": "supplier concentration", "quote": "reliance on a limited number of suppliers located outside the United States"},
        ],
        "SONY": [
            {"label": "component manufacturing concentration", "quote": "concentration of key component manufacturing among a small number of suppliers"},
        ],
    }

    matches = compare_themes(example_themes)
    print(json.dumps(matches, indent=2))
