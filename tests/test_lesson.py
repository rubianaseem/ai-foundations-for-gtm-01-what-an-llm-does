"""Tests that lesson 1 runs and that its outputs are what the docs say."""
import csv
import io
import os
import re
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import lesson  # noqa: E402
import llm_basics as L  # noqa: E402


class Fixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = L.load_records()
        cls.by_id = {r["record_id"]: r for r in cls.records}
        cls.corpus = L.load_corpus()
        cls.tok = L.ToyTokenizer.train(cls.corpus)
        cls.model = L.BigramModel.train(cls.corpus)


class TestSampleData(Fixtures):
    def test_sample_has_messy_edge_cases(self):
        self.assertGreaterEqual(len(self.records), 8)
        raw = (ROOT / "data" / "sample_leads.csv").read_text(encoding="utf-8")
        self.assertIn("N/A", raw)                                   # placeholder values
        self.assertTrue(any(r["first_name"] == "" for r in self.records))  # blank field
        self.assertTrue(any(r["first_name"].isupper() for r in self.records))  # odd casing
        self.assertTrue(any("@gmail." in r["email"] or "@hotmail." in r["email"] for r in self.records))
        self.assertTrue(any(not r["first_name"].isascii() or not r["last_name"].isascii() for r in self.records))
        companies = [r["company"].lower().replace(" ltd", "") for r in self.records]
        self.assertGreater(len(companies), len(set(companies)))      # duplicate company

    def test_sample_is_synthetic_only(self):
        # Every email and domain uses the reserved .example TLD.
        for r in self.records:
            self.assertTrue(r["email"].lower().endswith(".example"), r["email"])
        self.assertIn("SYNTHETIC", (ROOT / "data" / "synthetic_crm_corpus.txt").read_text())


class TestTokenizer(Fixtures):
    def test_round_trip(self):
        for r in self.records:
            for field in ("company", "email", "job_title", "first_name", "last_name", "notes"):
                tokens = self.tok.encode(r[field])
                self.assertEqual(L.ToyTokenizer.decode(tokens), r[field])

    def test_casing_changes_tokens(self):
        a = self.tok.encode("Northwind Analytics")
        b = self.tok.encode("northwind analytics")
        self.assertNotEqual(a, b)
        self.assertGreater(len(b), len(a))

    def test_non_english_names_use_byte_tokens(self):
        tokens = self.tok.encode("Zoë Øvergaard")
        self.assertTrue(any(t.startswith("<0x") for t in tokens))

    def test_training_is_deterministic(self):
        self.assertEqual(L.ToyTokenizer.train(self.corpus).merges, self.tok.merges)


class TestNextToken(Fixtures):
    def test_distribution_sums_to_one(self):
        for t in (0, 0.5, 1.0, 2.0):
            self.assertAlmostEqual(sum(self.model.distribution("a", t).values()), 1.0)

    def test_counts_match_corpus(self):
        dist = self.model.distribution("a", 1.0)
        self.assertAlmostEqual(dist["software"], 4 / 12)

    def test_temperature_zero_is_deterministic_across_seeds(self):
        outs = {tuple(self.model.generate("Kestrel Health is a", 0, seed=s)) for s in range(25)}
        self.assertEqual(len(outs), 1)
        self.assertEqual(" ".join(outs.pop()), "software company with 250 employees based in London .")

    def test_same_seed_same_output(self):
        for t in (0.7, 1.0, 1.5):
            a = self.model.generate("ACME CORP is a", t, seed=7)
            b = self.model.generate("ACME CORP is a", t, seed=7)
            self.assertEqual(a, b)

    def test_higher_temperature_varies_more(self):
        outs = {tuple(self.model.generate("x is a", 1.0, seed=s)) for s in range(25)}
        self.assertGreater(len(outs), 3)
        spreads = [L.entropy(self.model.distribution("a", t)) for t in (0, 0.7, 1.0, 1.5)]
        self.assertEqual(spreads, sorted(spreads))
        self.assertEqual(spreads[0], 0.0)

    def test_model_ignores_the_company_name(self):
        # Bigram model only looks at the last word, so the company never matters.
        a = self.model.generate("Kestrel Health is a", 1.0, seed=3)
        b = self.model.generate("Harbourline Retail KK is a", 1.0, seed=3)
        self.assertEqual(a, b)


class TestGrounding(Fixtures):
    def test_every_hallucinated_value_is_flagged(self):
        gaps = [r for r in self.records if L.missing_fields(r)]
        self.assertEqual(len(gaps), 6)
        flagged = 0
        for i, r in enumerate(gaps):
            fill = L.model_fill(self.model, r, lesson.HALLUCINATION_TEMPERATURE, seed=42 + i)
            self.assertEqual(set(fill["claims"]), {"industry", "employee_count", "city"})
            for c in L.grounding_check(r, fill["claims"]):
                self.assertEqual(c["status"], "UNSUPPORTED", c)
                flagged += 1
        self.assertEqual(flagged, 18)

    def test_values_in_record_are_supported(self):
        r = self.by_id["L-004"]
        checks = L.grounding_check(r, {"industry": "Logistics", "employee_count": "1200"})
        self.assertEqual([c["status"] for c in checks], ["SUPPORTED", "SUPPORTED"])

    def test_placeholder_is_not_evidence(self):
        r = self.by_id["L-008"]
        self.assertEqual(L.grounding_check(r, {"industry": "N/A"})[0]["status"], "UNSUPPORTED")

    def test_partial_words_do_not_count(self):
        # 'health' appears in 'Kestrel Health', but 'healthcare' does not.
        r = self.by_id["L-006"]
        self.assertEqual(L.grounding_check(r, {"industry": "healthcare"})[0]["status"], "UNSUPPORTED")
        # '200' inside the range '50-200' is not the same claim as 200 employees.
        self.assertEqual(L.grounding_check(r, {"employee_count": "200"})[0]["status"], "UNSUPPORTED")

    def test_string_match_is_not_truth(self):
        # Exercise 3: a number in the notes passes even though nobody verified it.
        r = self.by_id["L-008"]
        self.assertEqual(L.grounding_check(r, {"employee_count": "300"})[0]["status"], "SUPPORTED")

    def test_grounded_fill_never_invents(self):
        for r in self.records:
            safe = L.grounded_fill(r)
            for field, value in safe.items():
                self.assertEqual(value, "UNKNOWN" if L.is_empty(r[field]) else r[field])


class FakeBlock:
    def __init__(self, text):
        self.text = text


class FakeClient:
    """Stands in for anthropic.Anthropic() so no network call is made."""
    def __init__(self, text):
        self.messages = self
        self.text = text
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return type("Reply", (), {"content": [FakeBlock(self.text)]})()


class TestOptionalClaudePath(Fixtures):
    def test_claude_answer_goes_through_the_same_check(self):
        fake = FakeClient('{"industry": "Healthcare", "employee_count": "120", "city": "Dublin"}')
        result = L.claude_fill(self.by_id["L-006"], client=fake, model="test-model")
        self.assertEqual(fake.calls[0]["model"], "test-model")
        statuses = {c["field"]: c["status"] for c in L.grounding_check(self.by_id["L-006"], result["claims"])}
        self.assertEqual(statuses, {"industry": "UNSUPPORTED", "employee_count": "UNSUPPORTED", "city": "UNSUPPORTED"})

    def test_bad_json_gives_no_claims(self):
        result = L.claude_fill(self.by_id["L-006"], client=FakeClient("I am not sure."), model="m")
        self.assertEqual(result["claims"], {})


class TestLessonRuns(unittest.TestCase):
    def test_end_to_end_without_api_key(self):
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        proc = subprocess.run([sys.executable, "lesson.py"], cwd=ROOT, env=env,
                              capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = proc.stdout
        self.assertIn("MODE: SIMULATED", out)
        for n in range(1, 10):
            self.assertIn(f"STEP {n}.", out)
        self.assertIn("18 of 18 generated values are UNSUPPORTED", out)
        self.assertIn("Skipped (no --claude flag or no ANTHROPIC_API_KEY)", out)
        self.assertNotIn("Traceback", proc.stderr)

    def test_anthropic_not_imported_and_report_written(self):
        sys.modules.pop("anthropic", None)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(lesson.main(["--claude"]) if not os.environ.get("ANTHROPIC_API_KEY")
                             else lesson.main([]), 0)
        self.assertNotIn("anthropic", sys.modules)
        with open(ROOT / "output" / "lesson1_grounding_report.csv", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 18)

    def test_hubspot_style_headers_load(self):
        path = ROOT / "output" / "hubspot_style_test.csv"
        path.parent.mkdir(exist_ok=True)
        path.write_text("First Name,Last Name,Email,Job Title,Company Name,Industry,Number of Employees\n"
                        "Test,Person,t.p@co.example,CMO,Co Example,,N/A\n", encoding="utf-8")
        recs = L.load_records(path)
        self.assertEqual(recs[0]["company"], "Co Example")
        self.assertEqual(L.missing_fields(recs[0]), ["industry", "employee_count"])


class TestNoCrmWritesAndNoNetwork(unittest.TestCase):
    def test_code_has_no_http_or_crm_clients(self):
        for name in ("lesson.py", "llm_basics.py"):
            src = (ROOT / name).read_text(encoding="utf-8")
            for banned in ("requests", "urllib", "http.client", "hubspot", "simple_salesforce", "socket"):
                self.assertNotRegex(src, rf"^\s*(import|from)\s+{re.escape(banned)}", f"{banned} in {name}")


class TestDocs(unittest.TestCase):
    EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F]")

    def test_no_emojis_anywhere(self):
        for path in ROOT.rglob("*"):
            if path.is_file() and path.suffix in {".md", ".py", ".txt", ".csv", ".example"} \
                    and ".venv" not in path.parts and ".git" not in path.parts:
                self.assertIsNone(self.EMOJI.search(path.read_text(encoding="utf-8")), str(path))

    def test_readme_length_and_sections(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertLessEqual(len(readme.split()), 900)
        for heading in ("Where each step runs", "Quick start", "Try it yourself",
                        "Common beginner mistakes", "Where you'll see this for real", "Series index"):
            self.assertIn(heading, readme)
        self.assertIn("Built by Rubia Naseem, GTM Engineer (12+ yrs CRM/RevOps, HubSpot & Salesforce).", readme)

    def test_local_doc_links_exist(self):
        for md in [ROOT / "README.md", ROOT / "SETUP.md", *(ROOT / "docs").glob("*.md")]:
            for target in re.findall(r"\]\(([^)#]+)\)", md.read_text(encoding="utf-8")):
                if not target.startswith("http"):
                    self.assertTrue((md.parent / target).exists(), f"{md.name} -> {target}")


if __name__ == "__main__":
    unittest.main()
