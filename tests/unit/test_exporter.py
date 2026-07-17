import json
from datetime import datetime
from pathlib import Path

from openpyxl import load_workbook

from app.models import (AnalysisReport, Evidence, Keyword, KeywordResult,
                        MatchSpan, ReportMeta, Segment, Transcript)
from app.modules.exporter import export_report


def _sample_report() -> AnalysisReport:
    seg = Segment(idx=0, start=0, end=2, text="hello refund policy",
                  text_normalized="hello refund policy", lang="en")
    t = Transcript(full_text="hello refund policy",
                   full_text_normalized="hello refund policy",
                   dominant_lang="en", segments=[seg], duration_sec=2.0)
    kw = Keyword(idx=0, raw="refund policy", normalized="refund policy",
                 lang="en")
    kr = KeywordResult(
        keyword=kw, precision_hit=True,
        precision_matches=[MatchSpan(seg_idx=0, start_sec=0, end_sec=2,
                                     matched_text="refund policy",
                                     distance=0)],
        semantic_hit=True, semantic_confidence=0.95,
        semantic_evidence=[Evidence(seg_idx=0, start_sec=0, end_sec=2,
                                    quote="refund policy",
                                    reason="direct mention")],
    )
    meta = ReportMeta(started_at=datetime(2026, 1, 1),
                      finished_at=datetime(2026, 1, 1),
                      asr_model="w", llm_model="g",
                      total_llm_calls=1, approx_cost_usd=0.0)
    return AnalysisReport(
        audio_file="demo.mp3", duration_sec=2.0, dominant_lang="en",
        keywords_count=1, precision_score=100.0, semantic_score=100.0,
        per_keyword=[kr], transcript=t, meta=meta,
    )


def test_export_json(tmp_path: Path):
    r = _sample_report()
    p = export_report(r, "json", str(tmp_path / "r.json"))
    data = json.loads(Path(p).read_text())
    assert data["precision_score"] == 100.0
    assert data["per_keyword"][0]["keyword"]["raw"] == "refund policy"


def test_export_markdown(tmp_path: Path):
    r = _sample_report()
    p = export_report(r, "md", str(tmp_path / "r.md"))
    text = Path(p).read_text()
    assert "# Voice Keyword Analysis Report" in text
    assert "refund policy" in text
    assert "100.00" in text


def test_export_xlsx(tmp_path: Path):
    r = _sample_report()
    p = export_report(r, "xlsx", str(tmp_path / "r.xlsx"))
    wb = load_workbook(p)
    ws = wb["Keywords"]
    # header + 1 keyword row
    assert ws.max_row >= 2
    headers = [c.value for c in ws[1]]
    assert "keyword" in headers
    assert "precision_hit" in headers


def test_export_html(tmp_path: Path):
    r = _sample_report()
    p = export_report(r, "html", str(tmp_path / "r.html"))
    text = Path(p).read_text()
    assert "<html" in text.lower()
    assert "refund policy" in text
    assert "100" in text
