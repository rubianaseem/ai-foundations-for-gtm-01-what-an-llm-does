# Details

## API cost assumptions

The core lesson makes no API calls and costs nothing. Only `python lesson.py --claude` calls Anthropic, once per run.

I have no access to anyone's billing account, so these are assumptions, not measurements:

- One request per run. The prompt is one JSON record plus two sentences, which I assume is roughly 150 to 300 input tokens. Output is capped at 200 tokens (`max_tokens=200`).
- Default model `claude-haiku-4-5`. Anthropic's pricing page ([docs.anthropic.com/en/docs/about-claude/pricing](https://docs.anthropic.com/en/docs/about-claude/pricing), checked 4 Dec 2026) lists Claude Haiku 4.5 at $1 per million input tokens and $5 per million output tokens.
- Worst case under those assumptions: 300 x $1/1,000,000 + 200 x $5/1,000,000 = about $0.0013 per run.
- The same page notes that token counts for the same text depend on the model's tokenizer, so check token counts with the model you actually use. Prices change; check the page before relying on these numbers.

## Stack-swap table

| This lesson uses | Swap for | What changes |
|---|---|---|
| Synthetic `sample_leads.csv` | HubSpot contacts export or Salesforce leads report (CSV) | Add header names to `COLUMN_ALIASES` if needed |
| Toy BPE tokenizer | A real model's tokenizer or its token-counting API | Real counts; the code still only reads text |
| Toy bigram model | Claude via `--claude`, or another provider's SDK in `claude_fill` | Better language, same grounding check |
| String-match grounding check | Field-level provenance (which field, which source, when) | Stricter, and can treat notes differently from typed fields |
| CSV report in `output/` | A review sheet or queue for a person | Still no automatic CRM writes |

## Customise for your stack

- **Your fields:** add more fields to `missing_fields` and `grounded_fill` (for example lifecycle stage or lead source) and extend `CLAIM_RE` if you want the toy model to "fill" them.
- **Your placeholders:** add your team's filler values ("TBD", "unknown company", "-- none --") to `EMPTY_MARKERS`.
- **Your corpus:** replace `data/synthetic_crm_corpus.txt` with your own synthetic sentences to see how the toy model's guesses follow whatever it was trained on. Do not paste real customer data into a public repo.

## Honest production gaps

- The bigram model and tokenizer are teaching tools. They show the mechanics; they say nothing about how well any real model performs.
- The grounding check is string matching. It cannot verify truth, does not know which field a value came from, and a lucky guess that matches a note passes (exercise 3).
- The Claude path is tested only with a scripted fake client. I have not run it live for this lesson, so model names and response formats may need adjusting.
- There is no enrichment, no CRM connection and no write path. In production, filling missing fields needs a trusted data source, provenance per value, and a human approving anything written back.
- The sample has 8 synthetic rows. Real exports have encodings, delimiters and volumes this lesson does not test.
