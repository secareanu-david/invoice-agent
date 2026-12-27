-- Least privilege: each part of the system gets only what it needs.
-- The roles and their passwords are created in setup.py. A right that is not listed does not exist.

GRANT USAGE ON SCHEMA public TO reader, writer;

-- reader: matching and the MCP server. It cannot change anything, whatever the agent asks for.
GRANT SELECT ON suppliers, purchase_orders, po_lines, goods_receipts, invoices, doc_chunks
    TO reader;

-- writer: actions after approval. It adds results but cannot edit suppliers or orders,
-- and it cannot rewrite or delete the audit log.
GRANT SELECT ON suppliers TO writer;
GRANT SELECT, INSERT ON invoices, payments, email_drafts, decisions TO writer;
GRANT INSERT ON audit_log TO writer;

-- The saved state of the workflow. Its tables are created by LangGraph in setup.py.
GRANT SELECT, INSERT, UPDATE ON checkpoints, checkpoint_blobs, checkpoint_writes TO writer;
