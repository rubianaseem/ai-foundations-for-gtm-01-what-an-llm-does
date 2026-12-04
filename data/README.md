# Data (synthetic)

Everything in this folder is SYNTHETIC and invented for teaching. No real people, companies or mailboxes.

- `sample_leads.csv`: 8 messy lead records in a HubSpot/Salesforce-style layout. Edge cases on purpose: a duplicate person in different casing (L-001, L-002), blank and "N/A" values, personal email domains (L-003, L-005), accented and non-Latin names (L-003, L-004, L-005, L-007), a missing first name (L-006), a company named two ways (L-004, L-008), and a rough employee count hidden in free-text notes (L-008). Every email and domain uses the reserved `.example` top-level domain, including the "personal" ones, so no real mailbox is referenced.
- `synthetic_crm_corpus.txt`: 40 short CRM-style sentences the toy tokenizer and toy next-word model learn from. Lines starting with `#` are ignored.
