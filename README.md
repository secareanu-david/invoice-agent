# invoice-agent

**Agentic invoice verification with human approval, running fully on a local open-weight model.**

> **Status: work in progress.** The architecture is designed and the model choice was measured;
> the code is being built stage by stage. The roadmap below shows what is done.

A supplier invoice arrives as a PDF. The system extracts its data, matches it against the
purchase order and goods receipts, and sends only real discrepancies to an AI agent. The agent
investigates with read-only tools and must back every claim with evidence that code checks
again. Code, not the model, proposes pay, hold or clarify, and a human approves every action.

All data is synthetic. Payments and emails are simulated.

## Design principles

1. **The model reads and searches. Code calculates and decides. A human approves.**
2. The agent runs only when there is a discrepancy to investigate.
3. Every agent claim cites evidence (a record ID or an exact contract quote) that code verifies.
4. The agent has no tool that can change anything.
5. When something is uncertain, it goes to a human. The system does not guess.

## Architecture

```mermaid
flowchart TD
    A[Invoice PDF] --> S[Hidden text check<br/>code]
    S --> B[Data extraction<br/>vision LLM + structured output]
    B --> V{Values appear in the PDF?<br/>Totals add up?<br/>code}
    V -->|no| N[Manual review]
    V -->|yes| C[Three-way match with PO,<br/>receipts, supplier, history<br/>code]
    C -->|no discrepancy| P[Proposal<br/>code]
    C -->|discrepancies| D[Investigator agent<br/>LLM with tools]
    D <-->|read-only tools| M[MCP server<br/>orders, receipts, suppliers]
    D <-->|search_documents| R[(Hybrid RAG<br/>contracts)]
    D --> E{Evidence checks out?<br/>code}
    E -->|no, one retry| D
    E -->|yes| P
    E -->|still no| N
    P --> H[[Pause: a human decides]]
    N --> H
    H --> F[Action: simulated payment,<br/>hold or email draft]
```

## Stack

Python 3.13, LangGraph, LangChain, Model Context Protocol (MCP), PostgreSQL with pgvector,
FastAPI, Docker. The model is **Qwen3.5 4B** served by **Ollama** on a consumer 8 GB GPU:
no paid API, and documents never leave the machine.

## Contract search

Contracts are split into numbered clauses. A search combines two rankings, by meaning (local
`bge-small-en-v1.5` embeddings in pgvector) and by words (PostgreSQL full text), and returns five
clauses with their validity dates. Two rules protect it:

- The supplier is fixed by code. The agent writes only the query, so it cannot justify a payment
  with the contract of another supplier.
- Only documents listed in `data/contracts/manifest.json` with a matching hash are indexed. A
  planted or edited file stops the indexing.

Measured on 15 questions with `evals/retrieval.py`:

| Search | Right clause first | In the first 3 | In the first 5 |
|---|---|---|---|
| hybrid | 7/15 | 12/15 | 13/15 |
| vector | 10/15 | 13/15 | 14/15 |
| keyword | 6/15 | 7/15 | 10/15 |

Hybrid search did **not** beat vector search here. The set is small and each supplier has only
11 to 14 searchable clauses, so one question is not a real difference. Hybrid stays the default for
now, and will be judged again on the queries that the agent writes in the full evals.

## The investigator agent

The agent runs only when there is a discrepancy that is not possible fraud. The model chooses which
tools to call, then names one reason from a closed list for each discrepancy, with evidence. It
never says pay or hold.

Code then reads the evidence again from the database:

| Reason | What code checks |
|---|---|
| `CONTRACT_PRICE_CHANGE` | the exact quote is in this supplier's contract, valid on the invoice date, and contains this product and this price |
| `CHARGE_ALLOWED_BY_CONTRACT` | the same, for this kind of charge; all lines under one clause stay within its limit |
| `RECEIVED_ON_OTHER_PO` | the receipts exist, are for this supplier and product, are on another order that was not invoiced yet, and cover the missing quantity |
| `PARTIAL_DELIVERY`, `UNEXPLAINED` | nothing: the discrepancy stays open and the supplier is asked |

Rejected evidence gives the agent one more chance. After that, or when it reaches the limit of
steps, the invoice goes to a person.

Known limits: code proves that a quote exists and fits, not that the clause was understood, so the
reviewer sees the quote. Receipts used to explain one invoice are not reserved, so they could be
cited again. The small model ignores instructions printed in an invoice line, but often does not
report them. The full measurements come with the evals (M8).

## Approval by a person

The process is a LangGraph graph ([diagram](docs/workflow.mmd), exported from the code). Every run
stops before any action and its state is saved in PostgreSQL, so the answer can come days later and
in another process.

- The decision carries the SHA-256 hash of the proposal, so it applies only to what was reviewed.
- Choosing something else than the proposal needs a written reason, which goes to the audit log.
- A changed bank account or a duplicate can never be paid, whatever the reason.
- Just before a payment, code compares the invoice with the records again. If anything changed
  during the wait, the payment is refused.
- The payment, the audit entry and the result are saved in one transaction, once per run. Resuming
  twice does not pay twice.

Known limits: the reviewer's name is typed, not authenticated, until the API (M9). The saved state
holds the whole PDF and is never cleaned up.

## Roadmap

- [x] M0. Project skeleton, local model, database
- [x] M1. Synthetic data and invoice PDF generator
- [x] M2. PDF extraction with hidden-text detection and validation
- [x] M3. Three-way match and rule-based decision
- [x] M4. Read-only MCP server
- [x] M5. Hybrid RAG over supplier contracts
- [x] M6. Investigator agent with evidence verification
- [x] M7. LangGraph workflow with human-in-the-loop approval
- [ ] M8. Evals against rules-only and single-prompt baselines
- [ ] M9. API, review page, CI
- [ ] M10. Documentation and threat model (OWASP Top 10 for Agentic Applications)

## Run it locally

Requirements: [uv](https://docs.astral.sh/uv/), Docker, and [Ollama](https://ollama.com)
with `qwen3.5:4b` pulled.

```powershell
copy .env.example .env      # then set your own passwords and MCP_TOKEN
docker compose up -d
uv sync
uv run invoice-agent reset-data   # fills the database, writes PDFs, indexes the contracts
uv run pytest
uv run invoice-agent extract data/generated/S01.pdf   # needs Ollama running
uv run invoice-agent check --no-agent data/generated/S02.pdf   # rules only
uv run invoice-agent serve-mcp    # the agent's read-only tools; keep it running
uv run invoice-agent check data/generated/S03.pdf     # in a second terminal: with the agent
uv run invoice-agent show RUN_ID       # a waiting run; check prints its id and hash
uv run invoice-agent decide RUN_ID pay --hash HASH --reviewer ana
uv run invoice-agent continue RUN_ID   # after a failure, for example Ollama was not running
```

## The agent's access to data

The agent never sees SQL or a database password. It gets five narrow tools from an MCP server:

| Tool | Answers |
|---|---|
| `get_purchase_order` | What did we order, and at what price? |
| `list_receipts` | What arrived for this order? |
| `list_supplier_receipts` | Did this product arrive under another order? |
| `get_supplier` | Which IBAN and contact do we have on record? |
| `search_invoices` | What has this supplier already invoiced? |

The server connects as the database role `reader`, which can only `SELECT`, so a bug or a
manipulated model still cannot change anything. Every request needs a bearer token, arguments are
validated, and an unexpected error tells the client only which tool failed.

Limits: one shared token instead of OAuth, and the server listens only on this machine.
