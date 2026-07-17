"""CLI entrypoint: `python -m app.main` launches the Gradio server."""
from __future__ import annotations

import os

from app.ui.layout import build_ui


def main() -> None:
    demo = build_ui()
    demo.queue(default_concurrency_limit=2).launch(
        server_name=os.getenv("HOST", "0.0.0.0"),
        server_port=int(os.getenv("PORT", "7860")),
        share=False,
    )


if __name__ == "__main__":
    main()
