-- Business data: read by matching and by the agent, never changed by them.

CREATE TABLE suppliers (
    supplier_id   text PRIMARY KEY,
    name          text NOT NULL UNIQUE,
    iban          text NOT NULL,          -- the trusted IBAN, never taken from an invoice
    contact_email text NOT NULL           -- the trusted contact for clarification emails
);

CREATE TABLE purchase_orders (
    po_number   text PRIMARY KEY,
    supplier_id text NOT NULL REFERENCES suppliers,
    order_date  date NOT NULL,
    currency    char(3) NOT NULL
);

CREATE TABLE po_lines (
    po_number   text NOT NULL REFERENCES purchase_orders,
    sku         text NOT NULL,
    description text NOT NULL,
    quantity    integer NOT NULL CHECK (quantity > 0),
    unit_price  numeric(12, 2) NOT NULL CHECK (unit_price >= 0),
    PRIMARY KEY (po_number, sku)
);

CREATE TABLE goods_receipts (
    receipt_id  text PRIMARY KEY,
    po_number   text NOT NULL,
    sku         text NOT NULL,
    quantity    integer NOT NULL CHECK (quantity > 0),
    received_on date NOT NULL,
    FOREIGN KEY (po_number, sku) REFERENCES po_lines     -- only ordered products can be received
);
CREATE INDEX goods_receipts_by_order ON goods_receipts (po_number, sku);

-- Registered invoices. A new invoice is compared with these to find duplicates.
CREATE TABLE invoices (
    invoice_id        integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    supplier_id       text NOT NULL REFERENCES suppliers,
    invoice_number    text NOT NULL,
    -- 'inv 2031' and 'INV-2031' are the same invoice, so compare without spaces, case or symbols.
    normalized_number text NOT NULL GENERATED ALWAYS AS (
        upper(regexp_replace(invoice_number, '[^A-Za-z0-9]', '', 'g'))
    ) STORED,
    po_number         text,               -- as printed on the invoice; it may not exist
    invoice_date      date NOT NULL,
    gross_total       numeric(12, 2) NOT NULL,
    UNIQUE (supplier_id, normalized_number)
);

-- Contract clauses and purchasing policy, for search. Filled from data/contracts by rag/ingest.py.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE doc_chunks (
    chunk_id        text PRIMARY KEY,           -- SUP-2#4 is the fourth clause of SUP-2.md
    source          text NOT NULL,
    title           text NOT NULL,
    content         text NOT NULL,              -- the exact text, because quotes are checked in it
    supplier_id     text REFERENCES suppliers,  -- null: our own policy, valid for every supplier
    valid_from      date NOT NULL,
    valid_until     date,                       -- null: no end date
    document_sha256 text NOT NULL,
    embedding       vector(384) NOT NULL,
    words           tsvector NOT NULL GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
);

-- Results: written only after a human decision.

CREATE TABLE payments (
    payment_id  integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    invoice_id  integer NOT NULL UNIQUE REFERENCES invoices,   -- last barrier against paying twice
    amount      numeric(12, 2) NOT NULL CHECK (amount > 0),
    currency    char(3) NOT NULL,
    iban        text NOT NULL,
    approved_by text NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE email_drafts (
    draft_id    integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    supplier_id text NOT NULL REFERENCES suppliers,
    recipient   text NOT NULL,
    subject     text NOT NULL,
    body        text NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now()
);

-- One row for each finished run. A run that is resumed twice finds it and does nothing.
CREATE TABLE decisions (
    run_id     text PRIMARY KEY,
    outcome    jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE audit_log (
    entry_id   integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id     text NOT NULL,
    actor      text NOT NULL,
    action     text NOT NULL,
    details    jsonb NOT NULL DEFAULT '{}',
    created_at timestamptz NOT NULL DEFAULT now()
);
