This project now lives in [ai-foundations-for-gtm](https://github.com/rubianaseem/ai-foundations-for-gtm/tree/main/01-what-an-llm-does). This repository is archived and kept for history.

# AI Foundations for GTM, Lesson 1: What a Language Model Actually Does

**Tokens, next-token prediction, temperature and hallucination, taught on messy CRM lead records. About five minutes, no API key.**

Built by Rubia Naseem, GTM Engineer (12+ yrs CRM/RevOps, HubSpot & Salesforce).

Lesson 1 of 8 in my beginner series *AI foundations for GTM, RevOps and Marketing Ops*. Tested locally on synthetic data. The model here is a simulated teaching model, not real AI.

## Why I made this

I see plenty of beginner AI material for data and SQL people, usually explained with Shakespeare, Wikipedia or lists of names. I found very little built on the data GTM, RevOps and Marketing Ops people handle: "N/A" in the industry field, the same person twice in different casing, one company named three ways across HubSpot and Salesforce.

Lesson 1 answers one question: when you ask a model to "fill in the missing industry", what is it really doing?

## What you'll learn

- What a **token** is (a chunk of text the model reads as one unit) and why emails, odd casing and non-English names split into more of them
- Why a model only ever **predicts the next token** from patterns, and never looks anything up
- What **temperature** and a **seed** do, and why temperature 0 is consistent but not correct
- Why missing CRM fields invite **hallucination**: fluent values with nothing behind them
- How a simple, deterministic **grounding check** flags every generated value the record does not support

## Where each step runs

1. **GitHub** stores the code and the synthetic data.
2. **Your terminal** (Mac Terminal or the Cursor terminal) runs `lesson.py`. No API key needed.
3. **Optional Claude** (step 8) still runs through this same code, only with `--claude` and `ANTHROPIC_API_KEY` set.
4. **Output** is printed to your screen and written to `output/lesson1_grounding_report.csv` on your machine.
5. **No CRM writes.** No HubSpot or Salesforce client, and no network calls unless you opt into Claude.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # nothing to install for the core lesson
python lesson.py                  # add --pause to stop between steps
python -m unittest discover -s tests -t .
```

## Example output (real run, synthetic data)

```
  13 tokens  Zoë Øvergaard
             Z|o|<0xC3>|<0xAB>|_|<0xC3>|<0x98>|v|er|g|a|ar|d

  L-006: Kestrel Health is a healthcare company with 250 employees based in Austin .
  L-008: ACME CORP is a logistics company with 250 employees based in Leeds .

  L-006  industry        model said 'healthcare'   -> UNSUPPORTED safe value: UNKNOWN
  L-006  employee_count  model said '250'          -> UNSUPPORTED safe value: 50-200
  18 of 18 generated values are UNSUPPORTED by their record.
```

The model wrote "healthcare" because that word often follows "a" in its training text, not because it read the company name. The check catches it anyway.

## Try it yourself

1. Run `python lesson.py --seed 7`. Which completions change, and which stay the same? Why does temperature 0 never change?
2. In `data/sample_leads.csv`, fill in L-006's industry as `Healthcare` and rerun. What happens to that row in step 7?
3. L-008's notes say "about 300 people". If the model guessed 300, the check would say SUPPORTED. Is the value now verified?

Answers: [docs/ANSWERS.md](docs/ANSWERS.md).

## Common beginner mistakes

- **Treating fluent as true.** Confident wording says nothing about accuracy.
- **Setting temperature 0 and calling it safe.** You get the same guess every time.
- **Letting "N/A" count as data.** Placeholders must be treated as blanks before anything reads them.
- **Filling CRM fields with a model and no check.** Prefer UNKNOWN and route to a person or enrichment source.
- **Using the toy token counts to estimate a bill.** Every real model has its own tokenizer.

## Where you'll see this for real

- [call-transcript-evidence-gate](https://github.com/rubianaseem/call-transcript-evidence-gate) and [deal-evidence-engine](https://github.com/rubianaseem/deal-evidence-engine): quote-or-nothing grounding; model output counts only if it matches the source.
- [crm-import-failclosed-gate](https://github.com/rubianaseem/crm-import-failclosed-gate): unknown values are held for review instead of guessed.
- [event-lead-import-agent](https://github.com/rubianaseem/event-lead-import-agent): cleaning the kind of messy event lead list used here.

## Series index

1. What a language model actually does (this lesson)
2. [Prompts and structured output (JSON schemas, validation, retries) for classifying inbound leads](https://github.com/rubianaseem/ai-foundations-for-gtm-02-prompts-structured-output)
3. [Tools and function calling (read-only CRM lookup)](https://github.com/rubianaseem/ai-foundations-for-gtm-03-tools-function-calling)
4. [Embeddings and retrieval (similar accounts, past deals, RAG over a playbook)](https://github.com/rubianaseem/ai-foundations-for-gtm-04-embeddings-retrieval)
5. [Agents and loops (plan, act, observe, stop conditions) on lead routing](https://github.com/rubianaseem/ai-foundations-for-gtm-05-agents-loops)
6. [Evals for beginners (gold set, baseline, held-out, why a number can lie)](https://github.com/rubianaseem/ai-foundations-for-gtm-06-evals-for-beginners)
7. [Guardrails and human approval (fail closed, approval bound to a hash, prompt injection in CRM notes)](https://github.com/rubianaseem/ai-foundations-for-gtm-07-guardrails-human-approval)
8. [MCP for GTM (what it is, connecting a model to HubSpot/Slack-style tools, permission boundaries)](https://github.com/rubianaseem/ai-foundations-for-gtm-08-mcp-for-gtm)

Previous lesson: none, this is the first. Next lesson: [2, Prompts and structured output](https://github.com/rubianaseem/ai-foundations-for-gtm-02-prompts-structured-output).

## More

- [SETUP.md](SETUP.md): setup, swapping in a HubSpot export, optional Claude, troubleshooting
- [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md): the code explained line by line
- [docs/DETAILS.md](docs/DETAILS.md): API cost assumptions, stack swaps, production gaps
- [docs/ANSWERS.md](docs/ANSWERS.md): answers to the exercises
