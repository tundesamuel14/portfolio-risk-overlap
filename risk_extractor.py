"""
Extracts just the "Item 1A. Risk Factors" section out of a raw 10-K filing.

10-Ks are long (often 100+ pages) and mostly irrelevant to this project.
This module isolates the one section we actually care about so we don't
waste LLM tokens (or your free-tier rate limit) on the rest of the filing.

NOTE: This is the fiddliest part of the whole pipeline. Filing HTML is
inconsistent across companies. This regex-based approach works for most
modern filings but you WILL hit edge cases -- if it comes back empty or
suspiciously short for a given ticker, that's the first thing to debug.
"""

import re
from bs4 import BeautifulSoup


def html_to_clean_text(raw_html: str) -> str:
    """Strip HTML tags down to plain text, collapsing whitespace."""
    # Using html.parser (built-in) instead of lxml here -- some filings are
    # inline XBRL and get auto-detected as XML by lxml, which just prints a
    # harmless but noisy warning. html.parser sidesteps that entirely.
    soup = BeautifulSoup(raw_html, "html.parser")
    text = soup.get_text(separator="\n")
    # Collapse repeated blank lines
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def _stripped_window_contains(text: str, pos: int, phrase: str, window: int = 100) -> bool:
    """
    Checks whether `phrase` (with no spaces, e.g. "riskfactors") appears in
    the text starting at `pos`, AFTER stripping all whitespace/newlines
    from that window.

    Why: some filings (Microsoft's included) split a heading word across
    an inline tag, e.g. the text extracts as "RIS\\nK FACTORS" instead of
    "RISK FACTORS". A literal regex like r"risk\\s*factors" fails on this
    because the break lands INSIDE the word "risk", not between the two
    words. Stripping all whitespace before checking makes this robust to
    a line break landing anywhere.
    """
    snippet = text[pos:pos + window]
    stripped = re.sub(r"\s+", "", snippet).lower()
    return phrase in stripped


def _is_quoted_reference(text: str, pos: int, window: int = 40) -> bool:
    """
    Detects if this "Item 1A" occurrence is being CITED in a sentence
    (e.g. 'see "Item 1A. Risk Factors" for details') rather than being
    the actual section heading. Filings do this constantly to point
    readers elsewhere. The telltale sign: a closing quotation mark
    (straight or curly) shows up shortly after "Risk Factors" when it's
    a citation, but never when it's the real heading followed by the
    section's actual body text.
    """
    snippet = text[pos:pos + window]
    return bool(re.search(r'["\u201d\u2019\']', snippet))


def extract_risk_factors_section(clean_text: str, max_chars: int = 15000) -> str:
    """
    Finds the text between "Item 1A. Risk Factors" and the next
    "Item 1B" / "Item 2" heading.

    max_chars caps how much text we hand to the LLM -- risk sections can
    run long, and we mainly need the first several thousand characters
    to capture the main themes without blowing through token limits.
    """
    # Match every bare "item 1a" occurrence first (cheap, permissive), then
    # filter down using the whitespace-stripped check above -- this is more
    # robust than requiring "risk factors" as an unbroken literal string
    # right in the regex, which breaks on filings that split the word
    # across a line/tag boundary (see docstring on _stripped_window_contains).
    bare_start_pattern = re.compile(r"item\s*1a\b", re.IGNORECASE)
    bare_end_pattern = re.compile(r"item\s*1b\b|item\s*2\b", re.IGNORECASE)

    all_start_candidates = list(bare_start_pattern.finditer(clean_text))
    start_matches = [
        m for m in all_start_candidates
        if _stripped_window_contains(clean_text, m.end(), "riskfactors")
        and not _is_quoted_reference(clean_text, m.end())
    ]

    if not start_matches:
        raise ValueError(
            "Could not locate 'Item 1A. Risk Factors' in this filing. "
            "The filing format may differ from what this parser expects."
        )

    all_end_candidates = list(bare_end_pattern.finditer(clean_text))

    def find_section_end(search_from: int) -> int | None:
        for m in all_end_candidates:
            if m.start() <= search_from:
                continue
            if _is_quoted_reference(clean_text, m.start()):
                continue
            if _stripped_window_contains(clean_text, m.start(), "unresolved") or \
               _stripped_window_contains(clean_text, m.start(), "properties"):
                return m.start()
        return None

    # Filings usually mention "Item 1A" at least twice: once in the table
    # of contents (a short line) and once at the real section (thousands
    # of words follow). Rather than assume position, try EVERY match and
    # keep whichever produces the longest resulting section -- the real
    # section will always win by a wide margin.
    best_section = ""
    for start_match in start_matches:
        search_from = start_match.end()
        end_pos = find_section_end(search_from)

        if end_pos is not None:
            candidate = clean_text[search_from:end_pos]
        else:
            candidate = clean_text[search_from:search_from + max_chars]

        if len(candidate) > len(best_section):
            best_section = candidate

    section = best_section.strip()

    if len(section) > max_chars:
        section = section[:max_chars]

    if len(section) < 200:
        raise ValueError(
            "Extracted Risk Factors section looks too short -- likely "
            "matched the table of contents instead of the real section. "
            "Try adjusting the search logic for this filing."
        )

    return section


def get_risk_factors_text(raw_html: str, max_chars: int = 15000) -> str:
    """Convenience function: raw filing HTML in, clean risk text out."""
    clean_text = html_to_clean_text(raw_html)
    return extract_risk_factors_section(clean_text, max_chars=max_chars)


if __name__ == "__main__":
    # Quick manual test: python src/risk_extractor.py
    from dotenv import load_dotenv
    from edgar_fetch import get_latest_10k_text

    load_dotenv()

    result = get_latest_10k_text("AAPL")
    risk_text = get_risk_factors_text(result["raw_html"])
    print(f"Extracted {len(risk_text)} characters")
    print(risk_text[:500])
