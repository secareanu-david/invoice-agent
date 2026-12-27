"""Write docs/workflow.mmd from the real graph: uv run python scripts/export_graph.py"""

from pathlib import Path
from typing import Any, cast

from invoice_agent.workflow.graph import build_graph

if __name__ == "__main__":
    graph = build_graph(cast(Any, None), None)  # drawing runs no node, so no services are needed
    text = graph.get_graph().draw_mermaid()
    Path("docs/workflow.mmd").write_text(text, encoding="utf-8", newline="\n")
    print(text)
