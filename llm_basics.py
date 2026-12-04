"""Lesson 1 building blocks: a toy tokenizer, a toy next-token model,
temperature sampling, a fill-in-the-blank demo and a grounding check.

Everything here is SIMULATED. It is a teaching model trained on a small
synthetic corpus, not a real large language model. It uses only the Python
standard library, never touches the network and never writes to any CRM.
"""
from __future__ import annotations

import csv
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAMPLE_CSV = HERE / "data" / "sample_leads.csv"
CORPUS = HERE / "data" / "synthetic_crm_corpus.txt"

# Values that look filled in but carry no information.
EMPTY_MARKERS = {"", "n/a", "na", "none", "null", "-", "unknown", "tbc"}

# Column names we accept, so a HubSpot or Salesforce export can be swapped in.
COLUMN_ALIASES = {
    "record_id": ["record_id", "record id", "contact id", "lead id", "id"],
    "first_name": ["first_name", "first name", "firstname"],
    "last_name": ["last_name", "last name", "lastname"],
    "email": ["email", "email address"],
    "job_title": ["job_title", "job title", "title"],
    "company": ["company", "company name", "account name"],
    "company_domain": ["company_domain", "company domain name", "website", "domain"],
    "industry": ["industry"],
    "employee_count": ["employee_count", "number of employees", "employees", "numberofemployees"],
    "country": ["country", "country/region"],
    "lead_source": ["lead_source", "lead source", "original source"],
    "notes": ["notes", "description", "message"],
}


# ---------------------------------------------------------------- loading data
def is_empty(value: str | None) -> bool:
    """True for blanks and placeholder values such as 'N/A'."""
    return value is None or value.strip().lower() in EMPTY_MARKERS


def load_records(path: Path | str = SAMPLE_CSV) -> list[dict]:
    """Read a CSV and map its columns onto the lesson's field names."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        lookup = {name.strip().lower(): name for name in (reader.fieldnames or [])}
        records = []
        for i, row in enumerate(reader, start=1):
            rec = {}
            for field, aliases in COLUMN_ALIASES.items():
                source = next((lookup[a] for a in aliases if a in lookup), None)
                rec[field] = (row.get(source) or "").strip() if source else ""
            if not rec["record_id"]:
                rec["record_id"] = f"row-{i}"
            records.append(rec)
    return records


def load_corpus(path: Path | str = CORPUS) -> list[str]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


# ------------------------------------------------------------------- tokenizer
# Step 1 of a tokenizer: cut text into chunks (letters, digits, punctuation).
# Merges never cross chunk boundaries.
CHUNK_RE = re.compile(r"\s?[^\W\d_]+|\s?\d+|\s?[^\w\s]+|\s+")
BYTE_RE = re.compile(r"<0x([0-9A-F]{2})>")


def _symbols(chunk: str) -> list[str]:
    """ASCII characters stay as they are; anything else becomes UTF-8 bytes."""
    out = []
    for ch in chunk:
        if ord(ch) < 128:
            out.append(ch)
        else:
            out.extend(f"<0x{b:02X}>" for b in ch.encode("utf-8"))
    return out


class ToyTokenizer:
    """A tiny byte-pair-encoding (BPE) style tokenizer written for this lesson.

    Training repeatedly finds the most common pair of neighbouring pieces in
    the corpus and glues them into one new piece. Text that looks like the
    corpus ends up as a few long pieces; unusual text (odd casing, emails,
    accented names) ends up as many short pieces.
    """

    def __init__(self, merges: list[tuple[str, str]] | None = None):
        self.merges = merges or []

    @classmethod
    def train(cls, texts: list[str], num_merges: int = 300) -> "ToyTokenizer":
        words = Counter()
        for text in texts:
            for chunk in CHUNK_RE.findall(text):
                words[tuple(_symbols(chunk))] += 1
        merges = []
        for _ in range(num_merges):
            pairs = Counter()
            for word, freq in words.items():
                for a, b in zip(word, word[1:]):
                    pairs[(a, b)] += freq
            if not pairs:
                break
            # Most frequent pair; ties broken alphabetically so training is deterministic.
            best = min(pairs, key=lambda p: (-pairs[p], p))
            if pairs[best] < 2:
                break
            merges.append(best)
            words = Counter({_merge(w, best): f for w, f in words.items()})
        return cls(merges)

    def encode(self, text: str) -> list[str]:
        tokens = []
        for chunk in CHUNK_RE.findall(text):
            word = tuple(_symbols(chunk))
            for pair in self.merges:
                if len(word) == 1:
                    break
                word = _merge(word, pair)
            tokens.extend(word)
        return tokens

    @staticmethod
    def decode(tokens: list[str]) -> str:
        data = bytearray()
        for token in tokens:
            pos = 0
            for m in BYTE_RE.finditer(token):
                data.extend(token[pos:m.start()].encode("utf-8"))
                data.append(int(m.group(1), 16))
                pos = m.end()
            data.extend(token[pos:].encode("utf-8"))
        return data.decode("utf-8")


def _merge(word: tuple[str, ...], pair: tuple[str, str]) -> tuple[str, ...]:
    out, i = [], 0
    while i < len(word):
        if i < len(word) - 1 and (word[i], word[i + 1]) == pair:
            out.append(word[i] + word[i + 1])
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


def show_tokens(tokens: list[str]) -> str:
    """Render tokens readably: | between tokens, _ for a leading space."""
    return "|".join(t.replace(" ", "_") for t in tokens)


# ---------------------------------------------------------- next-token model
class BigramModel:
    """Counts which word follows which word in the corpus.

    A real model looks at thousands of previous tokens with billions of
    learned weights. This one looks at exactly one previous word. The idea it
    shares with a real model: given what came before, score every possible
    next token, pick one, repeat.
    """

    def __init__(self, counts: dict[str, Counter]):
        self.counts = counts

    @classmethod
    def train(cls, sentences: list[str]) -> "BigramModel":
        counts: dict[str, Counter] = defaultdict(Counter)
        for sentence in sentences:
            words = sentence.split()
            for prev, nxt in zip(words, words[1:]):
                counts[prev][nxt] += 1
        return cls(dict(counts))

    def distribution(self, prev: str, temperature: float = 1.0) -> dict[str, float]:
        """Probability of each next word after `prev`, reshaped by temperature.

        temperature 0  -> all probability on the most common next word
        temperature 1  -> probabilities proportional to the counts
        temperature >1 -> flatter: rare words get picked more often
        """
        counts = self.counts.get(prev)
        if not counts:
            return {}
        if temperature <= 0:
            best = min(counts, key=lambda w: (-counts[w], w))
            return {best: 1.0}
        # Same as softmax(log(count) / temperature).
        weights = {w: c ** (1.0 / temperature) for w, c in counts.items()}
        total = sum(weights.values())
        return {w: weights[w] / total for w in sorted(weights)}

    def generate(self, prompt: str, temperature: float = 1.0, seed: int = 42,
                 max_words: int = 12) -> list[str]:
        """Continue `prompt` one word at a time. Returns only the new words."""
        rng = random.Random(seed)
        prev = prompt.split()[-1]
        new_words: list[str] = []
        for _ in range(max_words):
            dist = self.distribution(prev, temperature)
            if not dist:
                break
            nxt = sample(dist, rng)
            new_words.append(nxt)
            if nxt == ".":
                break
            prev = nxt
        return new_words


def sample(dist: dict[str, float], rng: random.Random) -> str:
    """Pick one key from a probability table using a seeded random number."""
    r = rng.random()
    cumulative = 0.0
    items = sorted(dist.items())
    for word, p in items:
        cumulative += p
        if r < cumulative:
            return word
    return items[-1][0]


def entropy(dist: dict[str, float]) -> float:
    """How spread out a distribution is, in bits. 0 means one certain choice."""
    return abs(-sum(p * math.log2(p) for p in dist.values() if p > 0))


# ------------------------------------------------- hallucination and grounding
CLAIM_RE = re.compile(
    r"is a (?P<industry>[a-z]+) company with (?P<employee_count>[\d,]+) employees"
    r"(?: based in (?P<city>[A-Z][A-Za-z]+))?"
)


def company_label(record: dict) -> str:
    return record["company"] if not is_empty(record["company"]) else "This company"


def missing_fields(record: dict) -> list[str]:
    return [f for f in ("industry", "employee_count") if is_empty(record[f])]


def model_fill(model: BigramModel, record: dict, temperature: float, seed: int) -> dict:
    """Ask the toy model to 'complete' a record. It only ever continues text."""
    prompt = f"{company_label(record)} is a"
    words = model.generate(prompt, temperature=temperature, seed=seed)
    text = f"{prompt} {' '.join(words)}"
    m = CLAIM_RE.search(text)
    claims = {k: v for k, v in (m.groupdict().items() if m else []) if v}
    return {"prompt": prompt, "completion": text, "claims": claims}


def _normalise(text: str) -> str:
    text = text.lower()
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)  # 1,200 -> 1200
    return re.sub(r"\s+", " ", text).strip()


def record_text(record: dict) -> str:
    """All the evidence the record holds, ignoring the id and placeholder values."""
    parts = [v for k, v in record.items() if k != "record_id" and not is_empty(v)]
    return _normalise(" | ".join(parts))


def grounding_check(record: dict, claims: dict) -> list[dict]:
    """Flag every generated value that does not appear in the source record.

    This is a deliberately strict, dumb check: a value is SUPPORTED only if
    the same word or number is written somewhere in the record. It cannot
    tell you a value is true; it can only tell you the record does not back it.
    """
    evidence = record_text(record)
    results = []
    for field, value in claims.items():
        needle = _normalise(value)
        supported = bool(needle) and re.search(rf"(?<![\w-]){re.escape(needle)}(?![\w-])", evidence) is not None
        results.append({
            "record_id": record["record_id"],
            "field": field,
            "value": value,
            "status": "SUPPORTED" if supported else "UNSUPPORTED",
        })
    return results


def grounded_fill(record: dict) -> dict:
    """The boring, safe alternative: copy from the record or say UNKNOWN."""
    return {f: (record[f] if not is_empty(record[f]) else "UNKNOWN") for f in ("industry", "employee_count")}


# ------------------------------------------------------ optional real Claude
def claude_fill(record: dict, client=None, model: str | None = None) -> dict:
    """Ask Claude to fill the missing fields. Only used with --claude and a key.

    `client` can be injected (the tests pass a fake). The anthropic package is
    imported here, lazily, so the lesson never needs it otherwise.
    """
    import json
    import os

    if client is None:
        import anthropic  # optional dependency
        client = anthropic.Anthropic()
    model = model or os.environ.get("ANTHROPIC_MODEL", "claude-haiku-4-5")
    visible = {k: v for k, v in record.items() if k != "record_id"}
    prompt = (
        "Here is one CRM lead record as JSON:\n" + json.dumps(visible, ensure_ascii=False) +
        "\nFill in the company's industry, employee_count and city. "
        'Reply with JSON only, like {"industry": "...", "employee_count": "...", "city": "..."}.'
    )
    reply = client.messages.create(model=model, max_tokens=200,
                                   messages=[{"role": "user", "content": prompt}])
    text = "".join(getattr(block, "text", "") for block in reply.content)
    match = re.search(r"\{.*\}", text, re.S)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}
    claims = {k: str(v) for k, v in data.items()
              if k in ("industry", "employee_count", "city") and v not in (None, "")}
    return {"prompt": prompt, "completion": text, "claims": claims}
