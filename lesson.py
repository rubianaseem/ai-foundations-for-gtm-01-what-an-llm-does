"""Lesson 1: What a language model actually does, taught on messy CRM records.

Run:  python lesson.py
No API key needed. Everything before step 8 is SIMULATED with a toy model
trained on a small synthetic corpus. Nothing is written to any CRM; the only
file written is output/lesson1_grounding_report.csv on your own machine.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import llm_basics as L

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
HALLUCINATION_TEMPERATURE = 0.7


PAUSE = False


def step(number: int, title: str, explanation: str) -> None:
    if PAUSE and number > 1:
        input("\n  Press Enter for the next step...")
    print()
    print("=" * 72)
    print(f"STEP {number}. {title}")
    print("=" * 72)
    for line in explanation.strip().splitlines():
        print("  " + line.strip())
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", default=str(L.SAMPLE_CSV), help="lead CSV to use (default: synthetic sample)")
    parser.add_argument("--seed", type=int, default=42, help="random seed for sampling (default 42)")
    parser.add_argument("--claude", action="store_true",
                        help="also ask real Claude in step 8 (needs ANTHROPIC_API_KEY; costs money)")
    parser.add_argument("--pause", action="store_true", help="wait for Enter between steps")
    args = parser.parse_args(argv)
    global PAUSE
    PAUSE = args.pause
    started = time.time()

    print("LESSON 1: What a language model actually does")
    print("MODE: SIMULATED. Steps 1-7 use a toy next-word model trained on a")
    print("small synthetic corpus. It is not a real AI model and not Claude.")

    # ------------------------------------------------------------------ 1
    step(1, "Load messy CRM lead records", """
        A language model only ever sees text. Before we feed it anything, look at
        what real-world lead data looks like: duplicates, blanks, 'N/A', odd casing,
        personal email domains, accented names and conflicting company names.
        The sample file is synthetic. No real people or companies.""")
    records = L.load_records(args.csv)
    if not records:
        print(f"  No rows found in {args.csv}. Check the file has a header row and data rows.")
        return 1
    for r in records:
        missing = ", ".join(L.missing_fields(r)) or "-"
        print(f"  {r['record_id']:<6} {r['first_name'] or '(blank)':<8} {r['last_name']:<16} "
              f"{r['company']:<24} missing: {missing}")
    print(f"\n  {len(records)} records loaded from {Path(args.csv).name}")

    # ------------------------------------------------------------------ 2
    corpus = L.load_corpus()
    tokenizer = L.ToyTokenizer.train(corpus)
    step(2, "Tokens: how a model cuts text into pieces", f"""
        A token is a chunk of text the model treats as one unit: a word, part of a
        word, a symbol, or even a single byte. Our toy tokenizer learned
        {len(tokenizer.merges)} 'glue these two pieces together' rules from the corpus.
        Text that looks like the corpus becomes a few long tokens. Unusual text
        becomes many short ones. Shown below: | separates tokens, _ is a space,
        <0xC3> is one raw byte of a non-English character.""")
    picks = [(0, "company"), (1, "company"), (0, "email"), (1, "email"),
             (0, "job_title"), (5, "job_title"), (2, "name"), (4, "name")]
    examples = []
    for i, field in picks:
        if i < len(records):
            r = records[i]
            text = f"{r['first_name']} {r['last_name']}".strip() if field == "name" else r[field]
            if text:
                examples.append(text)
    for text in examples:
        tokens = tokenizer.encode(text)
        assert L.ToyTokenizer.decode(tokens) == text
        print(f"  {len(tokens):>3} tokens  {text}")
        print(f"             {L.show_tokens(tokens)}")
    print("\n  In the sample, the same company in different casing gives different tokens.")
    print("  To a model, 'Northwind Analytics Ltd' and 'northwind analytics' are different text.")
    print("  Real API usage is billed in tokens, and each real model has its own tokenizer,")
    print("  so these toy counts are for intuition only, not for estimating a bill.")

    # ------------------------------------------------------------------ 3
    model = L.BigramModel.train(corpus)
    step(3, "Next-token prediction: the only thing the model does", """
        Our toy model counted which word follows which word in the corpus.
        Given the previous word, it turns those counts into probabilities
        for every possible next word. A real model does the same job with far
        more context and learned weights, but the output is the same kind of
        thing: a probability for each possible next token.""")
    for prev in ("a", "with"):
        dist = model.distribution(prev, temperature=1.0)
        print(f"  After the word '{prev}':")
        for word, p in sorted(dist.items(), key=lambda kv: (-kv[1], kv[0])):
            print(f"     {word:<14} {p:5.0%}  {'#' * round(p * 40)}")

    # ------------------------------------------------------------------ 4
    step(4, "Generate one word at a time (temperature 0)", """
        Generation is a loop: look at the last word, pick a next word, append it,
        repeat until a full stop. At temperature 0 the model always takes the
        single most likely word, so the output never changes.""")
    demo = next((r for r in records if r["record_id"] == "L-006"), None) \
        or next((r for r in records if L.missing_fields(r)), records[0])
    prompt = f"{L.company_label(demo)} is a"
    prev, built = prompt.split()[-1], prompt
    for _ in range(10):
        dist = model.distribution(prev, temperature=0)
        if not dist:
            break
        nxt = next(iter(dist))
        built += " " + nxt
        print(f"  after '{prev}' -> '{nxt}'      {built}")
        if nxt == ".":
            break
        prev = nxt
    print(f"\n  Notice: the model never looked at {L.company_label(demo)!r}. It only looked at 'a'.")

    # ------------------------------------------------------------------ 5
    step(5, "Temperature and sampling", f"""
        Temperature reshapes the probabilities before a word is picked.
        0 = always the top word. 1 = pick in proportion to the counts.
        Above 1 = flatter, so rarer words appear more. The 'seed' fixes the
        random numbers, so the same seed and temperature give the same output.
        Seed used: {args.seed}.""")
    for t in (0, 0.7, 1.0, 1.5):
        dist = model.distribution("a", temperature=t)
        print(f"  temperature {t}: spread of choices after 'a' = {L.entropy(dist):.2f} bits")
        for i in range(3):
            words = model.generate(prompt, temperature=t, seed=args.seed + i)
            print(f"     seed {args.seed + i}: {prompt} {' '.join(words)}")
    again = model.generate(prompt, temperature=1.0, seed=args.seed)
    print(f"\n  Re-run temperature 1.0, seed {args.seed}: {prompt} {' '.join(again)}")
    print("  Same seed, same text. Temperature 0 is consistent; that is not the same as correct.")

    # ------------------------------------------------------------------ 6
    gaps = [r for r in records if L.missing_fields(r)]
    step(6, "Hallucination: ask the model to fill missing fields", f"""
        {len(gaps)} records are missing industry or employee count. We ask the toy model
        to 'complete' each one (temperature {HALLUCINATION_TEMPERATURE}). It produces fluent, confident text,
        because fluent text is what next-token prediction produces. It has no
        way to know these companies; it continues the pattern it was trained on.
        That is what people call hallucination.""")
    fills = []
    for i, r in enumerate(gaps):
        result = L.model_fill(model, r, HALLUCINATION_TEMPERATURE, seed=args.seed + i)
        fills.append((r, result))
        print(f"  {r['record_id']}: {result['completion']}")

    # ------------------------------------------------------------------ 7
    step(7, "Grounding check: is each generated value in the source record?", """
        A deterministic rule, not AI: every generated value must appear in the
        record itself, or it is flagged UNSUPPORTED. 'N/A' and blanks count as
        no evidence. The safe alternative is to copy what the record says and
        write UNKNOWN for the rest, then let a person or an enrichment source fill it.""")
    report = []
    for r, result in fills:
        checks = L.grounding_check(r, result["claims"])
        safe = L.grounded_fill(r)
        for c in checks:
            c["safe_value"] = safe.get(c["field"], "UNKNOWN")
            report.append(c)
            print(f"  {c['record_id']}  {c['field']:<15} model said {c['value']!r:<14} -> {c['status']:<11}"
                  f" safe value: {c['safe_value']}")
    unsupported = sum(c["status"] == "UNSUPPORTED" for c in report)
    control = next((x for x in records if x["record_id"] == "L-004"), None)
    if control is not None:
        print("\n  Control: values that ARE in the record must pass, or the check is useless.")
        for c in L.grounding_check(control, {"industry": "logistics", "employee_count": "1200"}):
            print(f"  {c['record_id']}  {c['field']:<15} value {c['value']!r:<20} -> {c['status']}")
    print(f"\n  {unsupported} of {len(report)} generated values are UNSUPPORTED by their record.")
    OUTPUT_DIR.mkdir(exist_ok=True)
    out = OUTPUT_DIR / "lesson1_grounding_report.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["record_id", "field", "value", "status", "safe_value"])
        writer.writeheader()
        writer.writerows(report)
    print(f"  Report written locally to output/{out.name}. Nothing was written to any CRM.")

    # ------------------------------------------------------------------ 8
    step(8, "Optional: the same check on real Claude", """
        Runs only with --claude and ANTHROPIC_API_KEY set. Claude is far better
        at language than the toy model, but it still cannot see facts that are
        not in the record, so the grounding check still applies.""")
    if args.claude and os.environ.get("ANTHROPIC_API_KEY"):
        r = demo
        try:
            result = L.claude_fill(r)
        except Exception as exc:  # network, auth or missing package
            print(f"  Claude call failed: {type(exc).__name__}: {exc}")
        else:
            print(f"  REAL CLAUDE reply for {r['record_id']}: {result['completion'].strip()}")
            for c in L.grounding_check(r, result["claims"]):
                print(f"  {c['field']:<15} {c['value']!r:<20} -> {c['status']}")
    else:
        print("  Skipped (no --claude flag or no ANTHROPIC_API_KEY). The lesson is complete without it.")

    # ------------------------------------------------------------------ 9
    step(9, "What to remember", """
        1. A model reads and writes tokens, and messy CRM text becomes more tokens.
        2. It predicts the next token from patterns; it does not look anything up.
        3. Temperature changes variety, not truth. Temperature 0 can be confidently wrong.
        4. Missing data invites fluent guesses. Check each value against the source.
        5. Prefer UNKNOWN over a guess, and keep a human on anything that gets written.""")
    print(f"  Finished in {time.time() - started:.2f} seconds. SIMULATED run; no CRM writes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
