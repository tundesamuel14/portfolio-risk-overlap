# Hidden Risk Overlap Finder

Most portfolio "diversification" tools tell you **whether** two stocks move together, using price history. This tool tells you **why** — by reading what each company itself says it's worried about, and finding shared risks that haven't shown up in price correlation yet.

## The idea

Every public company files a "Risk Factors" section (Item 1A) in its annual report (10-K), publicly and for free via the SEC. Two stocks can share a real, concrete risk — the same supplier, the same customer, the same commodity, the same region — long before that shows up as price correlation.

This tool:
1. Pulls the Risk Factors section for each ticker you give it, straight from SEC EDGAR.
2. Uses a free LLM API to summarize each company's risks into plain-language themes.
3. Cross-references themes across your holdings to find shared exposures, quoting the original language.
4. Pulls actual historical price correlation for comparison.
5. Flags the interesting case: **shared risk theme, but low price correlation** — a hidden connection the market hasn't priced in together yet.

## Why the output can actually be trusted

Generic sentiment/AI tools give you a confident-sounding answer with no way to check it. This tool is built around the opposite instinct — every claim has to survive independent verification before it's shown to you, not just be "probably right":

- **Every quote is checked against the real filing text**, word for word (whitespace-normalized). If the model paraphrases or invents a quote, it's silently dropped rather than shown as if it were real.
- **Every match goes through a second, isolated check**: a narrow yes/no question asking "would this risk hit both companies from the *same side* of the relationship?" This catches a real failure mode found during testing — the model initially matched one company's *supplier* risk to a different company's *customer* risk, just because both mentioned "a small number of" counterparties. Isolating that judgment into its own focused question (instead of trusting it inside one big generation call) is what caught it.
- **Self-comparison is blocked** at both the prompt and code level, so a company can never get matched against its own other risks.

You can see this working in the console output — every dropped theme or rejected match is printed with the reason it failed, so nothing is silently hidden from you.

## Example output (real result, from actual testing)

```
NVDA <-> AMD (match strength: strong, price correlation: 0.49)
Shared risk: Reliance on third-party manufacturers for production, creating supply and quality risks

  NVDA 10-K: "Dependency on third-party suppliers and their technology to manufacture,
  assemble, test, or package our products reduces our control over product quantity
  and quality, manufacturing yields, and product delivery schedules..."

  AMD 10-K: "We rely on third parties to manufacture our products, and if they are
  unable to do so on a timely basis in sufficient quantities and using competitive
  technologies, our business could be materially adversely affected."
```

And a subtler one, from an MSFT/AAPL-style pairing that isn't obviously connected on the surface:

```
MSFT <-> GOOGL (match strength: moderate, price correlation: 0.107)
Shared risk: High costs and operational complexity for AI compute infrastructure

  MSFT 10-K: "We are incurring significant costs to build and maintain infrastructure
  to support cloud-based and AI services, reducing operating margins."

  GOOGL 10-K: "To meet the compute capacity demands of AI training and inference...
  we are entering into significant leasing arrangements with third party operators,
  which may increase costs and operational complexity."
```

Note the low price correlation (0.107) despite both companies facing the same underlying cost pressure — this is exactly the kind of connection a plain correlation matrix would miss entirely.

## Setup

1. Clone this repo.
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Get a free API key (no credit card required):
   - **Cerebras** (recommended — 1M tokens/day, the most generous free tier): https://cloud.cerebras.ai
   - **Groq** (fast, but only 100K tokens/day — you'll hit this fast if iterating a lot): https://console.groq.com
   - **Google AI Studio** (backup / largest context window): https://aistudio.google.com
4. Copy `.env.example` to `.env` and fill in your key:
   ```
   cp .env.example .env
   ```
5. Run it:
   ```
   python main.py --tickers AAPL MSFT NVDA
   ```

Or open `colab_demo.ipynb` in Google Colab and run the cells — no local setup needed, just paste your API key when prompted.

**A note on free-tier model catalogs:** they change, sometimes within weeks. If you get a "model not found" error, don't guess — run this to see exactly what your account can access right now:
```python
from llm_client import list_available_models
print(list_available_models())
```
Then update `default_model` for your provider in `src/llm_client.py`. This is a single line to change, by design.

## Project structure

```
src/
  edgar_fetch.py       fetch a company's latest 10-K from SEC EDGAR
  risk_extractor.py    isolate the Item 1A Risk Factors text from the raw filing
  llm_client.py         swappable Cerebras/Groq/Gemini client with automatic retry on rate limits
  theme_extractor.py   summarize a company's risk text into themes, verified against the source
  theme_compare.py     find shared themes across companies, with quote + same-side verification
  price_correlation.py pull price history and compute correlation via yfinance
  report.py             combine everything into a readable, evidence-backed report
main.py                 CLI entry point that runs the full pipeline
```

## Notes / limitations

- Uses the most recently filed 10-K for each ticker. Non-US companies or companies that file 20-F instead of 10-K aren't supported yet.
- The same-side verification is deliberately conservative — it's built to favor **missing** a real match over **showing** a false one, since the whole point of this tool is trustworthy output. This means a genuinely related pair can occasionally come back with 0 matches. That's working as intended, not a bug.
- LLM theme-matching quality depends on which free-tier model is available at the time — see `src/llm_client.py` and the model-discovery note above.
- This is an analysis tool, not investment advice. It surfaces *possible* shared exposures for you to investigate further, it doesn't predict price moves.

## License

MIT
