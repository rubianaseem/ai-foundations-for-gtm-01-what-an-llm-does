# Walkthrough: the code, line by line

Two files do all the work. `llm_basics.py` holds the building blocks. `lesson.py` calls them in nine numbered steps and prints an explanation before each one. Read this next to the code; the snippets below are copied from it.

Everything here is a SIMULATED teaching model. It shows the shape of what a real model does, at a size you can read in one sitting.

## Part 1: `llm_basics.py`

### Loading messy data

```python
EMPTY_MARKERS = {"", "n/a", "na", "none", "null", "-", "unknown", "tbc"}

def is_empty(value):
    return value is None or value.strip().lower() in EMPTY_MARKERS
```

- `EMPTY_MARKERS` lists values that look filled in but say nothing. A CRM happily stores "N/A" as text; to a model it is just more words.
- `is_empty` lowercases and trims before comparing, so "N/A", " n/a " and "NA" are all treated as blank.

```python
COLUMN_ALIASES = {"company": ["company", "company name", "account name"], ...}
```

- Maps the lesson's field names onto the header names HubSpot and Salesforce exports use, so you can swap in your own file with `--csv`.

`load_records` opens the CSV with `utf-8-sig` (this quietly removes the invisible marker Excel adds to the start of UTF-8 files), finds each field's column through the aliases, trims every value, and gives rows without an id a `row-N` id.

### The tokenizer

```python
CHUNK_RE = re.compile(r"\s?[^\W\d_]+|\s?\d+|\s?[^\w\s]+|\s+")
```

- Cuts text into chunks before any merging: a run of letters, a run of digits, a run of punctuation, or whitespace. Each chunk may start with one space. Real tokenizers do a similar first cut.

```python
def _symbols(chunk):
    ...
        if ord(ch) < 128:
            out.append(ch)
        else:
            out.extend(f"<0x{b:02X}>" for b in ch.encode("utf-8"))
```

- Plain English letters stay as themselves. Anything else (the "ë" in Zoë, the "ễ" in Nguyễn) is broken into its raw UTF-8 bytes, shown as `<0xC3>`. This is why non-English names cost more tokens: one visible letter can be two or three tokens.

```python
for _ in range(num_merges):
    pairs = Counter()
    for word, freq in words.items():
        for a, b in zip(word, word[1:]):
            pairs[(a, b)] += freq
    best = min(pairs, key=lambda p: (-pairs[p], p))
    if pairs[best] < 2:
        break
    merges.append(best)
    words = Counter({_merge(w, best): f for w, f in words.items()})
```

This is the training loop of byte-pair encoding (BPE), the family of methods most real tokenizers use.

- Count every pair of neighbouring pieces across the corpus.
- `best` is the most frequent pair. `min` with `(-count, pair)` means "highest count, ties broken alphabetically", so training gives the same result every time.
- Stop when no pair appears at least twice.
- Remember the pair as a merge rule, and glue that pair together everywhere.

After about 290 merges, words the corpus repeats ("Northwind", " RevOps") have become single tokens. Words it never saw stay in small pieces.

`encode` applies the same merge rules, in the same order, to new text. `decode` turns tokens back into text, rebuilding bytes from the `<0x..>` pieces. The test `test_round_trip` checks that decode(encode(text)) gives back exactly the original text for every field in the sample.

### The next-word model

```python
for sentence in sentences:
    words = sentence.split()
    for prev, nxt in zip(words, words[1:]):
        counts[prev][nxt] += 1
```

- For each pair of neighbouring words, add one to "how often `nxt` followed `prev`". That table is the whole model. It is called a bigram model because it looks at two words at a time. For readability it predicts whole words; real models predict tokens.

```python
if temperature <= 0:
    best = min(counts, key=lambda w: (-counts[w], w))
    return {best: 1.0}
weights = {w: c ** (1.0 / temperature) for w, c in counts.items()}
total = sum(weights.values())
return {w: weights[w] / total for w in sorted(weights)}
```

- Temperature 0: put all probability on the most common next word.
- Otherwise raise each count to the power `1 / temperature` and divide by the total so the numbers add up to 1. Temperature 1 leaves the counts as they are. Below 1, big counts get bigger relative to small ones (sharper). Above 1, the gaps shrink (flatter). Mathematically this is the same as the "softmax with temperature" real models use.

```python
def generate(self, prompt, temperature=1.0, seed=42, max_words=12):
    rng = random.Random(seed)
    prev = prompt.split()[-1]
    ...
        nxt = sample(dist, rng)
        new_words.append(nxt)
        if nxt == ".":
            break
        prev = nxt
```

- `random.Random(seed)` creates a random number generator that produces the same sequence for the same seed. That is what makes sampled output reproducible.
- `prev = prompt.split()[-1]`: the model only looks at the last word of the prompt. This is why "Kestrel Health is a" and "Harbourline Retail KK is a" get identical continuations with the same seed (`test_model_ignores_the_company_name`). Real models see far more context, but they still produce text from patterns, not from a lookup.
- The loop picks a word, appends it, and makes it the new `prev`, until a full stop or 12 words.

`sample` draws one random number between 0 and 1 and walks through the probabilities until their running total passes it. `entropy` measures how spread out the choices are (0 bits means one certain choice); step 5 prints it to show temperature flattening the distribution.

### Hallucination and grounding

```python
def model_fill(model, record, temperature, seed):
    prompt = f"{company_label(record)} is a"
    words = model.generate(prompt, temperature=temperature, seed=seed)
    text = f"{prompt} {' '.join(words)}"
    m = CLAIM_RE.search(text)
```

- Builds a prompt from the company name, lets the model continue it, then uses `CLAIM_RE` to pull out the industry, employee count and city it wrote. Those are the model's "claims".

```python
def record_text(record):
    parts = [v for k, v in record.items() if k != "record_id" and not is_empty(v)]
    return _normalise(" | ".join(parts))
```

- Joins every non-placeholder value in the record into one lowercase string. This is all the evidence the record holds. `_normalise` also turns "1,200" into "1200" so formatting does not cause false alarms.

```python
supported = bool(needle) and re.search(rf"(?<![\w-]){re.escape(needle)}(?![\w-])", evidence) is not None
```

- A value is SUPPORTED only if it appears in the evidence as a whole word or number. The lookarounds stop partial matches: "health" in "Kestrel Health" does not support "healthcare", and "200" inside "50-200" does not support "200 employees".
- This check is deterministic: plain code, no AI, same answer every time. It cannot prove a value is true, only that the record backs it (see exercise 3).

`grounded_fill` is the safe alternative: copy the field if the record has it, otherwise write UNKNOWN.

`claude_fill` is only used by step 8. It imports `anthropic` inside the function, so the package is never needed unless you ask for Claude. It sends the record, asks for JSON, pulls out the first `{...}` block, and returns claims in the same shape as `model_fill`, so the same grounding check applies. The tests pass in a fake client, so no test ever calls the network.

## Part 2: `lesson.py`

- `step()` prints a numbered heading and the plain-English explanation. With `--pause` it waits for Enter first.
- Step 1 loads the CSV and prints which fields each record is missing.
- Step 2 trains the tokenizer on the synthetic corpus and prints token splits for company names, emails, job titles and names. The `assert` on decode is a built-in sanity check.
- Step 3 trains the bigram model and prints the probability table after "a" and after "with".
- Step 4 generates one word at a time at temperature 0, printing every choice.
- Step 5 generates three samples at four temperatures and reruns one to show the same seed gives the same text.
- Step 6 asks the model to fill each record with missing fields, at temperature 0.7, each with seed `base + position`.
- Step 7 runs the grounding check, prints a control on L-004 (values that are in the record must pass, otherwise the check would be useless), and writes `output/lesson1_grounding_report.csv`.
- Step 8 calls Claude only if `--claude` is given and `ANTHROPIC_API_KEY` is set; any failure is printed, not raised.
- Step 9 prints the five things to remember.

## Common beginner mistakes (in the code)

- **Forgetting to normalise before comparing.** "1,200" and "1200" are the same number; "N/A" is not a value.
- **Matching substrings.** `"health" in "kestrel health"` is True in Python. Use whole-word matching for evidence checks.
- **Assuming a seed makes everything reproducible.** It only does if the input, order and code are identical too (exercise 2).
- **Importing an optional package at the top of the file.** Then everyone has to install it. Import it where it is used.
- **Testing only the failure case.** A check that flags everything passes a "catches hallucinations" test. The L-004 control and `test_values_in_record_are_supported` prove it also lets real values through.
