"""Export AnalysisReport to JSON, HTML, Excel, or Markdown."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from openpyxl import Workbook

from app.models import AnalysisReport
from app.ui.report_html import render_html


Format = Literal["json", "html", "xlsx", "md"]


def _to_markdown(r: AnalysisReport) -> str:
    lines: list[str] = []
    lines.append(f"# Voice Keyword Analysis Report\n")
    lines.append(f"- Audio: `{r.audio_file}`  ")
    lines.append(f"- Duration: {r.duration_sec:.1f}s  ")
    lines.append(f"- Language: {r.dominant_lang}  ")
    lines.append(f"- Keywords: {r.keywords_count}\n")
    lines.append(f"## Scores\n")
    lines.append(f"- **Precision Touch:** {r.precision_score:.2f}")
    lines.append(f"- **Semantic Mention:** {r.semantic_score:.2f}\n")
    lines.append("## Per-keyword results\n")
    lines.append("| # | Keyword | Precision | Semantic (conf) | Evidence |")
    lines.append("|---|---|---|---|---|")
    for i, k in enumerate(r.per_keyword, 1):
        prec = "✅" if k.precision_hit else "❌"
        sem = f"{'✅' if k.semantic_hit else '❌'} ({k.semantic_confidence:.2f})"
        ev = " / ".join(f"[{e.start_sec:.1f}-{e.end_sec:.1f}] \"{e.quote}\""
                        for e in k.semantic_evidence) or "—"
        lines.append(f"| {i} | {k.keyword.raw} | {prec} | {sem} | {ev} |")
    return "\n".join(lines) + "\n"


def _to_xlsx(r: AnalysisReport, path: str) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    ws.append(["audio_file", r.audio_file])
    ws.append(["duration_sec", r.duration_sec])
    ws.append(["dominant_lang", r.dominant_lang])
    ws.append(["keywords_count", r.keywords_count])
    ws.append(["precision_score", r.precision_score])
    ws.append(["semantic_score", r.semantic_score])

    kws = wb.create_sheet("Keywords")
    kws.append(["idx", "keyword", "lang",
                "precision_hit", "precision_matches_count",
                "semantic_hit", "semantic_confidence",
                "evidence_quotes", "evidence_timestamps"])
    for k in r.per_keyword:
        quotes = " || ".join(e.quote for e in k.semantic_evidence)
        stamps = " || ".join(f"{e.start_sec:.1f}-{e.end_sec:.1f}"
                             for e in k.semantic_evidence)
        kws.append([
            k.keyword.idx, k.keyword.raw, k.keyword.lang,
            "yes" if k.precision_hit else "no",
            len(k.precision_matches),
            "yes" if k.semantic_hit else "no",
            round(k.semantic_confidence, 3),
            quotes, stamps,
        ])
    wb.save(path)


def export_report(report: AnalysisReport, fmt: Format, output_path: str) -> str:
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "json":
        p.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    elif fmt == "html":
        p.write_text(render_html(report), encoding="utf-8")
    elif fmt == "xlsx":
        _to_xlsx(report, str(p))
    elif fmt == "md":
        p.write_text(_to_markdown(report), encoding="utf-8")
    else:
        raise ValueError(f"Unknown format: {fmt}")
    return str(p)
