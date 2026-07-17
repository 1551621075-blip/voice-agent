"""HTML report template rendered with jinja2."""
from __future__ import annotations

from jinja2 import Template

from app.models import AnalysisReport


_TEMPLATE = Template(r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Voice Keyword Analysis Report</title>
<style>
  body { font-family: -apple-system, "Segoe UI", "Helvetica Neue", sans-serif;
         max-width: 960px; margin: 24px auto; color: #222; padding: 0 16px; }
  h1 { border-bottom: 2px solid #eee; padding-bottom: 8px; }
  .scores { display: flex; gap: 24px; margin: 16px 0; }
  .score { flex: 1; padding: 16px; border-radius: 12px;
           background: linear-gradient(135deg,#f7fafc,#eef2ff); }
  .score .num { font-size: 40px; font-weight: 700; color: #4f46e5; }
  .score .lbl { color: #6b7280; }
  table { border-collapse: collapse; width: 100%; margin-top: 8px; }
  th, td { border: 1px solid #e5e7eb; padding: 8px 10px; text-align: left;
           vertical-align: top; font-size: 14px; }
  th { background: #f9fafb; }
  .hit  { color: #16a34a; font-weight: 700; }
  .miss { color: #dc2626; }
  .quote { color: #374151; font-style: italic; }
  .ts { color: #4f46e5; font-family: ui-monospace, monospace; }
  small { color: #6b7280; }
</style>
</head>
<body>
<h1>Voice Keyword Analysis Report</h1>
<small>Audio: {{ r.audio_file }} · {{ '%.1f'|format(r.duration_sec) }}s ·
Language: {{ r.dominant_lang }} · Keywords: {{ r.keywords_count }}</small>

<div class="scores">
  <div class="score">
    <div class="lbl">Precision Touch</div>
    <div class="num">{{ '%.2f'|format(r.precision_score) }}</div>
  </div>
  <div class="score">
    <div class="lbl">Semantic Mention</div>
    <div class="num">{{ '%.2f'|format(r.semantic_score) }}</div>
  </div>
</div>

<table>
  <thead>
    <tr><th>#</th><th>Keyword</th><th>Precision</th>
        <th>Semantic (confidence)</th><th>Evidence</th></tr>
  </thead>
  <tbody>
    {% for k in r.per_keyword %}
    <tr>
      <td>{{ loop.index }}</td>
      <td><strong>{{ k.keyword.raw }}</strong></td>
      <td class="{{ 'hit' if k.precision_hit else 'miss' }}">
        {{ '✅' if k.precision_hit else '❌' }}
        {% if k.precision_matches %}
          <br><small>{{ k.precision_matches|length }} match(es)</small>
        {% endif %}
      </td>
      <td class="{{ 'hit' if k.semantic_hit else 'miss' }}">
        {{ '✅' if k.semantic_hit else '❌' }}
        ({{ '%.2f'|format(k.semantic_confidence) }})
      </td>
      <td>
        {% for e in k.semantic_evidence %}
          <div>
            <span class="ts">[{{ '%.1f'|format(e.start_sec) }}-{{ '%.1f'|format(e.end_sec) }}]</span>
            <span class="quote">"{{ e.quote }}"</span>
            <br><small>{{ e.reason }}</small>
          </div>
        {% endfor %}
      </td>
    </tr>
    {% endfor %}
  </tbody>
</table>
<small>Generated at {{ r.meta.finished_at }} · asr={{ r.meta.asr_model }} · llm={{ r.meta.llm_model }} · llm_calls={{ r.meta.total_llm_calls }}</small>
</body>
</html>
""", autoescape=True)


def render_html(report: AnalysisReport) -> str:
    return _TEMPLATE.render(r=report)
