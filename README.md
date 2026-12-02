# Naqaab (नक़ाब — "veil")

Privacy-first PII detection and redaction for text, documents and images, with first-class
support for Indian identifiers. Live at `naqaab.kravlone.xyz` (coming soon).

**Principles:** client data never leaves the device in browser mode; server mode is in-memory
only, logs no content and calls no third-party APIs. Recall-first accuracy, measured and published.

## Status

| Phase | Scope | State |
|---|---|---|
| 1 | Pattern + checksum recognizers, context scoring, analyzer | ✅ |
| 2 | Transformer NER (names, addresses, orgs), ONNX int8 | ⏳ |
| 3 | Redaction operators + REST API | ⏳ |
| 4 | PDF / image / DOCX / XLSX / CSV + metadata stripping | ⏳ |
| 5 | Web UI + in-browser mode | ⏳ |
| 6 | LLM privacy gateway, MCP server, CLI | ⏳ |
| 7 | Hardening, observability, deploy | ⏳ |

## Detection (pattern layer)

| Category | Entities |
|---|---|
| India | Aadhaar (Verhoeff), PAN, GSTIN (mod-36 checksum), IFSC, UPI ID, Voter ID (EPIC), passport, driving licence, vehicle registration, PIN code |
| Global | Email, phone (libphonenumber), credit card (Luhn + IIN), IBAN (mod-97), IPv4/IPv6, MAC, URL, US SSN, dates |
| Financial | Bank account numbers (context-gated) |
| Secrets | AWS, GitHub, Anthropic, OpenAI, Google, Slack, Stripe keys, JWTs, private keys, `password=` values |

Each match gets a base score; validators (checksums) gate or demote matches, nearby context
words ("DOB", "A/C no") boost them, negative context ("order", "invoice") demotes them, and an
O(n log n) merge resolves overlaps by score then span length.

```python
from naqaab.analyzer import Analyzer

Analyzer().analyze("Aadhaar 2345 6789 0124, call +91 98765 43210",
                   allow_list=["support@acme.com"], deny_list=["Project Falcon"])
```

## Development

```bash
python -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/pytest -q && .venv/bin/ruff check . && .venv/bin/mypy
.venv/bin/python eval/bench_speed.py
```
