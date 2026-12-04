# Setup

Everything below runs on your own machine. You need Python 3.10 or newer. No API key, no CRM login and no internet connection are needed for the core lesson.

## 1. Get the code and make a virtual environment

A virtual environment (venv) is a private folder of Python packages for one project, so nothing you install here affects anything else.

```bash
git clone https://github.com/rubianaseem/ai-foundations-for-gtm-01-what-an-llm-does.git
cd ai-foundations-for-gtm-01-what-an-llm-does
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # installs nothing; the lesson uses only the standard library
```

## 2. Run the sample lesson

```bash
python lesson.py              # all 9 steps, about a second to run, about five minutes to read
python lesson.py --pause      # stop after each step; press Enter to continue
python lesson.py --seed 7     # different random numbers for the sampling steps
python -m unittest discover -s tests -t .
```

The only file written is `output/lesson1_grounding_report.csv`, on your machine.

## 3. Optional: real Claude in step 8

This costs a small amount of money on your Anthropic account (see [docs/DETAILS.md](docs/DETAILS.md)). It sends one record to Anthropic's API. Use synthetic data, or check your company's data policy first.

```bash
pip install -r requirements-optional.txt
export ANTHROPIC_API_KEY=your-key-here      # never commit this
export ANTHROPIC_MODEL=claude-haiku-4-5     # optional override
python lesson.py --claude
```

Without both `--claude` and the key, step 8 prints "Skipped" and nothing is sent anywhere. Claude's answer goes through the same grounding check as the toy model's. I have tested this path with a scripted fake client only, not a live call.

## 4. Use your own data (for example a HubSpot export)

1. In HubSpot, go to Contacts, choose a small view (10 to 50 rows is plenty), and export it as CSV. In Salesforce, a Leads report exported as CSV works the same way.
2. Include these columns if you have them: First Name, Last Name, Email, Job Title, Company Name, Industry, Number of Employees, Country/Region, Notes. Missing columns are treated as blank.
3. Run `python lesson.py --csv path/to/your_export.csv`.

Column names are matched in `COLUMN_ALIASES` in `llm_basics.py`; add your own header names there if yours differ. The code only reads the CSV; it never connects to HubSpot or Salesforce and never writes back. Keep real exports out of git: put them outside this folder or in `output/`, which is ignored.

## 5. Extending it with an AI coding tool

Open the folder in Cursor, Claude Code, Codex CLI or Grok and ask for one change at a time, then rerun the tests. Prompts that work well:

- "Add a trigram model (two previous words) next to the bigram model and print both in step 4."
- "Add a test that fails if any generated value in the report is marked SUPPORTED but is not in the record."
- "Add my CRM's header names to COLUMN_ALIASES."

Read the diff before accepting it, and keep the rule that nothing writes to a CRM.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `python: command not found` | Use `python3`, or activate the venv first. |
| `ModuleNotFoundError: llm_basics` | Run commands from the repo folder, not from `tests/`. |
| Step 8 says "Skipped" | Expected without `--claude` and `ANTHROPIC_API_KEY`. |
| `Claude call failed: ModuleNotFoundError` | `pip install -r requirements-optional.txt` inside the venv. |
| `Claude call failed: AuthenticationError` | Check the key; create a new one in the Claude Console if needed. |
| Weird characters in names | Save the CSV as UTF-8. Excel: "CSV UTF-8 (Comma delimited)". |
