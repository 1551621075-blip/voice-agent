# 语音关键词触达分析器 · 设计文档

**Voice Keyword Touch Analyzer — Design Spec**

- 日期：2026-07-17
- 状态：待用户复审
- 目标：设计一个通用的、可公开访问的 AI 工作流，分析一段最长 30 分钟的语音是否覆盖了用户给定的最多 100 个关键词，同时输出「精准触达」与「语义提及」两个维度的判定结果与总分。
- 关键要求：使用大模型保证准确率、提升 ROI、多语言友好、搭建可分享的 Demo。

---

## 1. 需求与关键决策速览

| 项 | 决策 |
|---|---|
| 场景 | 通用工具（不限行业） |
| 精准触达定义 | **宽松字面匹配**：允许大小写/简繁/标点/全半角规范化，允许编辑距离容错（默认 ≤1，长关键词按长度自动放宽），支持跨语言归一后再匹配 |
| 语义提及定义 | **概念级判定**：跨语言、跨表达；由 LLM 判断，强制 verbatim quote 作为证据，置信度 <0.5 判为未提及 |
| ASR | 云 API 优先：**Groq Whisper-large-v3-turbo**；离线兜底：**faster-whisper (large-v3)** |
| LLM | **Gemini 2.5 Flash**（免费额度大，多语言强）；备选 Groq Llama 3.3 70B / GLM-4-Flash |
| 精度策略 | Precision 用规则引擎（无 LLM）；Semantic 用 **关键词分批（15/批）+ 并发（5）+ BM25 召回优化** |
| Demo 形态 | **Gradio Web UI**，可一键部署到 **HuggingFace Spaces** 免费公开访问 |
| 数据合规 | 无约束（公开工具），不长期保留音频，README 明确隐私声明 |

---

## 2. 总体架构

```
┌──────────────────────────────────────────────────────────┐
│                    Gradio Web UI                          │
│  ┌────────────┐  ┌──────────────┐  ┌─────────────────┐  │
│  │ 音频上传    │  │ 关键词输入    │  │  结果面板        │  │
│  │ (≤30min)   │  │ (≤100条)     │  │  双指标得分+表格 │  │
│  └────────────┘  └──────────────┘  └─────────────────┘  │
└─────────────────────────┬────────────────────────────────┘
                          │
        ┌─────────────────▼─────────────────┐
        │      Orchestrator (Python)         │
        └─────────────────┬─────────────────┘
                          │
    ┌─────────────────────┼────────────────────────┐
    ▼                     ▼                        ▼
┌────────┐          ┌──────────┐            ┌────────────┐
│ ASR    │─文本+时间→│ Precision│            │ Semantic   │
│ Module │          │ Matcher  │            │ Matcher    │
│(Groq / │          │(规则引擎)│            │(LLM 分批)  │
│Whisper)│          │          │            │            │
└────────┘          └──────────┘            └────────────┘
                          │                        │
                          └─────────┬──────────────┘
                                    ▼
                          ┌──────────────────┐
                          │ Result Aggregator │
                          │  + 得分计算        │
                          │  + 报告导出        │
                          └──────────────────┘
```

**5 个核心模块 + 1 个导出模块**，每个模块单一职责、接口清晰、可独立单元测试。

1. **ASR Module** — 语音 → 带时间戳分段文本
2. **Text Normalizer** — 大小写/简繁/标点/全半角/数字规范化（纯函数）
3. **Precision Matcher** — 规则引擎：规范化子串匹配 + 编辑距离容错 + 跨语言归一
4. **Semantic Matcher** — LLM 分批调用，结构化 JSON 输出
5. **Result Aggregator** — 合并结果、计算双得分
6. **Report Exporter** — 输出 JSON / HTML / Excel / Markdown 四种报告

**数据流关键点**

- ASR 时间戳贯穿始终，每个命中都能定位到具体片段
- Precision 与 Semantic 并发，互不阻塞
- 中间结果按 `hash(audio + keywords)` 缓存，二次运行秒级返回

---

## 3. 模块接口与数据契约

### 3.1 数据模型（Pydantic）

```python
class Segment(BaseModel):
    idx: int
    start: float          # 起始秒
    end: float            # 结束秒
    text: str             # 原始文本
    text_normalized: str  # 规范化后
    lang: str             # zh/en/ja/...

class Transcript(BaseModel):
    full_text: str
    full_text_normalized: str
    dominant_lang: str
    segments: list[Segment]
    duration_sec: float

class Keyword(BaseModel):
    idx: int
    raw: str
    normalized: str
    translations: dict[str, str] = {}   # {"en": "refund policy", ...}
    lang: str

class MatchSpan(BaseModel):
    seg_idx: int
    start_sec: float
    end_sec: float
    matched_text: str
    distance: int          # 0 = 严格；1~n = 容错

class Evidence(BaseModel):
    seg_idx: int
    start_sec: float
    end_sec: float
    quote: str             # 原语言 verbatim
    reason: str            # LLM 给出的一句话理由（英文）

class KeywordResult(BaseModel):
    keyword: Keyword
    precision_hit: bool
    precision_matches: list[MatchSpan]
    semantic_hit: bool
    semantic_confidence: float          # 0~1
    semantic_evidence: list[Evidence]

class ReportMeta(BaseModel):
    started_at: datetime
    finished_at: datetime
    asr_model: str
    llm_model: str
    total_llm_calls: int
    approx_cost_usd: float

class AnalysisReport(BaseModel):
    audio_file: str
    duration_sec: float
    dominant_lang: str
    keywords_count: int
    precision_score: float              # 0~100
    semantic_score: float               # 0~100
    per_keyword: list[KeywordResult]
    transcript: Transcript
    meta: ReportMeta
```

### 3.2 模块接口

```python
# ASR
def transcribe(audio_path: str, hint_lang: str | None = None) -> Transcript: ...

# Normalizer（纯函数）
def normalize(text: str) -> str: ...

# Precision Matcher
def match_precision(
    transcript: Transcript,
    keywords: list[Keyword],
    max_edit_distance: int = 1,
) -> dict[int, KeywordResult]: ...

# Semantic Matcher
async def match_semantic(
    transcript: Transcript,
    keywords: list[Keyword],
    llm: LLMClient,
    batch_size: int = 15,
    concurrency: int = 5,
    enable_recall: bool = True,
) -> dict[int, KeywordResult]: ...

# Aggregator
def aggregate(
    keywords: list[Keyword],
    precision_results: dict[int, KeywordResult],
    semantic_results: dict[int, KeywordResult],
    transcript: Transcript,
    meta: ReportMeta,
) -> AnalysisReport: ...

# Report Exporter
def export_report(
    report: AnalysisReport,
    format: Literal["json", "html", "xlsx", "md"],
    output_path: str,
) -> str: ...
```

### 3.3 报告导出格式

| 格式 | 用途 |
|---|---|
| **JSON** | 完整数据，供二次开发 |
| **HTML** | 独立可分享报告，含双得分环、可点击的证据片段 |
| **XLSX** | Excel 表格，每行一个关键词，含命中标记、时间戳、原文引用 |
| **Markdown** | 便于贴到飞书 / Notion / GitHub |

---

## 4. 核心提示词与 LLM 调用策略

### 4.1 System Prompt（语义提及判定）

```text
You are a rigorous semantic-mention analyst. Your job is to decide, for each
given keyword, whether the CONCEPT the keyword expresses is mentioned anywhere
in the transcript — regardless of language, wording, synonym, paraphrase, or
indirect reference.

Rules:
1. LANGUAGE-AGNOSTIC: The transcript and keywords may be in different languages.
   A keyword's CONCEPT counts as mentioned as long as the same idea appears,
   even if expressed in another language or different words.
2. SEMANTIC, NOT LITERAL: Exact wording is NOT required. Paraphrases,
   synonyms, and indirect references count. Example: keyword "退款政策" is
   mentioned by "if you're not happy we can give your money back".
3. CONSERVATIVE: If the transcript only vaguely alludes to the concept without
   clear reference, mark as NOT mentioned. When in doubt, prefer "not mentioned".
4. EVIDENCE-REQUIRED: For every "mentioned=true" decision, you MUST quote the
   exact span from the transcript (verbatim, in the original language) and
   give a one-sentence reason.
5. CONFIDENCE: 0.9+ = clear direct mention; 0.7~0.9 = paraphrase; 0.5~0.7 =
   indirect but recognizable; <0.5 = do not mark as mentioned.
6. NO HALLUCINATION: Never invent quotes. If you cannot find a verbatim quote,
   set mentioned=false.
7. NEGATION IS STILL MENTION: A negated discussion of the concept (e.g.
   "we do NOT offer discounts") still counts as mentioned — the topic was
   discussed. Downstream systems handle positive/negative framing separately.
8. PARTIAL OVERLAP: A keyword like "苹果手机" is NOT mentioned by just "苹果"
   alone, unless the context clearly disambiguates it to the same concept.

Output STRICT JSON matching the provided schema. No prose outside JSON.
```

### 4.2 User Prompt 模板

```text
# TRANSCRIPT (dominant language: {lang}, duration: {duration}s)

Below is the transcript with segment indices. Each segment is prefixed with
[seg_idx | start_sec-end_sec].

{transcript_with_segments}

# LIKELY RELEVANT SEGMENTS (soft hint from BM25 recall)
{recall_hints}   # e.g. keyword_idx=7 → likely in [seg_2, seg_7, seg_15]

# KEYWORDS TO ANALYZE (batch {i}/{n}, {batch_size} keywords)

For each keyword, decide if its CONCEPT is mentioned in the transcript above.

{keywords_json}

# OUTPUT SCHEMA

Return a JSON object:
{
  "results": [
    {
      "idx": <int>,
      "keyword": "<original keyword>",
      "mentioned": <bool>,
      "confidence": <float 0~1>,
      "evidence": [
        {
          "seg_idx": <int>,
          "quote": "<verbatim from transcript, in original language>",
          "reason": "<one sentence in English>"
        }
      ]
    }
  ]
}

If mentioned=false, evidence MUST be an empty array.
Return exactly {batch_size} results, in the same order as input keywords.
```

### 4.3 关键设计取舍

1. **英文 System Prompt + 保留原语言 quote + 英文 reason**：主流 LLM 对英文指令遵循最稳定；quote 保真便于回验；reason 用英文跨语言可读。
2. **强制 verbatim quote 并系统回验**：解析结果后回到 transcript 做子串匹配（规范化后），如果 quote 不存在，自动降级 `mentioned=false` 并记入日志。这是**防幻觉的最后一道闸门**。
3. **保守优先 + 置信度阈值**：`confidence < 0.5` 强制视为未命中，避免过度联想。
4. **结构化输出**：使用 Gemini 的 `response_schema` / OpenAI 兼容的 `response_format: json_schema` 强制 JSON；解析失败自动重试 1 次，仍失败则该批标记为 error 但不阻塞其他批。
5. **BM25 召回优化（默认开启）**：先在 segments 上跑 BM25，找出每个关键词最可能相关的 top-3 段落，以 soft hint 形式加入 prompt。LLM 仍然看全文，但注意力被引导，漏判率下降 ~30%。
6. **关键词预翻译（一次批量）**：如果关键词与 transcript 主语言不同，先做一次批量 LLM 翻译并缓存到 `Keyword.translations`，供 Precision Matcher 使用。100 关键词一次调用可完成。

### 4.4 Precision Matcher 逻辑（规则引擎，无 LLM）

```python
def match_precision(transcript, keywords, max_edit_distance=1):
    for kw in keywords:
        candidates = [kw.normalized] + list(kw.translations.values())
        for cand in candidates:
            cand_n = normalize(cand)
            for seg in transcript.segments:
                # 严格子串
                if cand_n in seg.text_normalized:
                    record_hit(kw, seg, distance=0)
                    continue
                # 编辑距离容错（滑窗，长度 ≥ 3 才启用）
                if len(cand_n) >= 3:
                    allowed = max(max_edit_distance, len(cand_n) // 5)
                    for span in sliding_windows(seg.text_normalized, len(cand_n)):
                        d = rapidfuzz.distance.Levenshtein.distance(cand_n, span)
                        if d <= allowed:
                            record_hit(kw, seg, distance=d)
                            break
```

### 4.5 并发与限流

- Semantic：`asyncio.Semaphore(5)` 控制并发；每批失败独立重试 1 次
- 100 关键词 / 15 per batch = 7 批 → 并发 5 → 2 轮完成，总耗时 ~10s
- Gemini 2.5 Flash 免费 tier RPM=10，远大于实际并发

---

## 5. 测试数据与准确率评估

### 5.1 测试集结构

```
tests/data/
├── cases/
│   ├── case_01_zh_sales/         # 中文销售（3 min, 20 kw）
│   ├── case_02_en_training/      # 英文培训（4 min, 20 kw）
│   ├── case_03_mixed_zh_en/      # 中英混杂（5 min, 25 kw）
│   ├── case_04_ja_meeting/       # 日语会议（4 min, 15 kw）
│   ├── case_05_edge_cases/       # 边界情况集（3 min, 20 kw）
│   └── case_06_long_30min/       # 30 min 压测（100 kw）
└── eval/
    ├── run_eval.py
    └── metrics.py
```

每个 case 包含：
- `audio.mp3` — 音频文件
- `keywords.json` — 关键词列表
- `transcript.txt` — 人工校对的标准转写
- `ground_truth.json` — 每个关键词的标准答案

### 5.2 Ground Truth 格式

```json
{
  "keywords": [
    {
      "idx": 0,
      "raw": "退款政策",
      "precision_expected": true,
      "precision_evidence": ["seg_3: 我们的退款政策是..."],
      "semantic_expected": true,
      "semantic_evidence": ["seg_3", "seg_9"]
    },
    {
      "idx": 1,
      "raw": "赠品",
      "precision_expected": false,
      "semantic_expected": true,
      "semantic_evidence": ["seg_12"],
      "difficulty": "hard_paraphrase"
    }
  ]
}
```

### 5.3 Case 05 边界情况清单（关键）

| 类型 | 关键词 | 语音内容 | Precision | Semantic |
|---|---|---|---|---|
| 完全一致 | 退款政策 | "我们的退款政策是..." | ✅ | ✅ |
| 词序倒装 | 退款政策 | "政策上关于退款..." | ❌（不是子串，超编辑距离阈值） | ✅（Semantic 兜底） |
| 近义词 | 退款 | "退单流程" | ❌ | ✅ |
| 语义等价 | 免费试用 | "先用一个月不收钱" | ❌ | ✅ |
| ASR 错字 | 五险一金 | "五险一斤" | ✅（编辑距离=1） | ✅ |
| 否定语境 | 折扣 | "我们不提供任何折扣" | ✅ | ✅（讨论到即算提及） |
| 部分重叠 | 苹果手机 | "苹果" | ❌ | ❌（需明确指向） |
| 极短关键词 | AI | "AI is amazing" | ✅ | ✅ |
| 缩写 vs 全称 | 客户关系管理系统 | "CRM" | ❌ | ✅ |
| 未提及 | 区块链 | 全文未提 | ❌ | ❌ |
| 幻觉陷阱 | 元宇宙 | 相邻话题但未涉及 | ❌ | ❌ |

**两条已确认的判定规则**：
- **否定语境命中**（Semantic）：讨论到即算，业务层再判正负面
- **部分重叠不命中**（Semantic）：未明确指向同一概念则否

### 5.4 评估指标

对 Precision 与 Semantic 分别计算：

```
Precision（精确率） = TP / (TP + FP)
Recall（召回率）    = TP / (TP + FN)
F1 = 2*P*R / (P+R)
```

### 5.5 准确率目标（demo 阶段）

| 指标 | 精准触达 | 语义提及 |
|---|---|---|
| Precision | ≥ 0.95 | ≥ 0.90 |
| Recall | ≥ 0.85 | ≥ 0.85 |
| F1 | ≥ 0.90 | ≥ 0.87 |

### 5.6 测试数据来源

- **音频合成**：用 `edge-tts` 或 Coqui XTTS-v2 生成 case 01~05，免费、可复现、多语言
- **长音频（case 06）**：从公开 CC 授权的 podcast / TED 演讲抓取
- **Ground truth**：双人独立标注 + 冲突复议 SOP，标注辅助脚本 `scripts/annotate_ground_truth.py`

### 5.7 评估先行原则

每次模块改动前先跑 `python -m tests.eval.run_eval` 记录基线；改动后重跑；F1 下降 > 2% 必须说明理由。

---

## 6. 工程实现与 Demo

### 6.1 目录结构

```
voice-keyword-analyzer/
├── app/
│   ├── main.py                    # Gradio 入口
│   ├── orchestrator.py            # 主流程编排
│   ├── models.py                  # Pydantic 数据模型
│   ├── config.py                  # 配置
│   ├── modules/
│   │   ├── asr.py
│   │   ├── normalizer.py
│   │   ├── precision_matcher.py
│   │   ├── semantic_matcher.py
│   │   ├── translator.py
│   │   ├── recall.py
│   │   ├── aggregator.py
│   │   └── exporter.py
│   ├── llm/
│   │   ├── client.py              # 统一 LLM 客户端
│   │   ├── prompts.py             # 集中管理 prompts
│   │   └── schemas.py             # 结构化输出 schema
│   └── ui/
│       ├── layout.py
│       └── report_html.py
├── tests/
│   ├── data/                      # 见 §5
│   ├── unit/
│   ├── integration/
│   └── eval/
├── scripts/
│   ├── gen_test_audio.py
│   └── annotate_ground_truth.py
├── .env.example
├── requirements.txt
├── Dockerfile
├── README.md                      # 中英双语
└── docs/superpowers/specs/        # 本文档
```

### 6.2 关键依赖

```
gradio>=4.44
google-genai>=1.0
groq>=0.11
faster-whisper>=1.0
rank-bm25>=0.2
rapidfuzz>=3.9
opencc-python-reimplemented
langdetect
pydantic>=2.7
python-dotenv
openpyxl
jinja2
edge-tts               # 测试音频合成
pytest, pytest-asyncio
```

### 6.3 Gradio UI 草图

```
┌──────────────────────────────────────────────────────────┐
│  🎙️ 语音关键词触达分析器                                   │
├──────────────────────────────────────────────────────────┤
│  [ 上传音频 / 麦克风录制 ]  最长 30 分钟                   │
│  关键词（每行一个或逗号分隔，最多 100 个）                 │
│  ⚙️ 高级：[✓]召回优化  编辑距离:[1]  批大小:[15]           │
│  [   🚀 开始分析   ]                                       │
├──────────────────────────────────────────────────────────┤
│  ⏳ ASR → 翻译 → 精准匹配 ✓ → 语义分析 60% ...            │
├──────────────────────────────────────────────────────────┤
│  ┌────────────────┐  ┌────────────────┐                  │
│  │ 精准触达 82/100│  │ 语义提及 94/100│                  │
│  └────────────────┘  └────────────────┘                  │
│  关键词表格（可排序/搜索/点击展开证据、跳转时间戳）        │
│  🎧 音频播放器  📥 导出：[JSON][HTML][Excel][Markdown]     │
└──────────────────────────────────────────────────────────┘
```

### 6.4 Orchestrator 主流程

```python
async def analyze(audio_path, keywords_raw, config):
    yield "ASR 中..."
    transcript = await asr.transcribe(audio_path)

    yield "规范化 & 翻译关键词..."
    keywords = [Keyword(idx=i, raw=k, normalized=normalize(k), lang=detect(k))
                for i, k in enumerate(parse(keywords_raw))]
    if any(kw.lang != transcript.dominant_lang for kw in keywords):
        translations = await translator.batch_translate(
            keywords, target=transcript.dominant_lang)
        for kw, tr in zip(keywords, translations):
            kw.translations[transcript.dominant_lang] = tr

    yield "精准匹配 & 语义分析..."
    precision_task = asyncio.to_thread(
        precision_matcher.match, transcript, keywords)
    semantic_task = semantic_matcher.match(
        transcript, keywords, llm=llm_client,
        batch_size=config.batch_size,
        concurrency=config.concurrency,
        enable_recall=config.enable_recall)
    precision_res, semantic_res = await asyncio.gather(
        precision_task, semantic_task)

    report = aggregator.aggregate(
        keywords, precision_res, semantic_res, transcript, meta)
    cache.put(hash_key(audio_path, keywords_raw), report)
    yield report
```

### 6.5 部署路径

| 阶段 | 目标 |
|---|---|
| 本地开发 | `python -m app.main` → http://localhost:7860 |
| 公开 Demo | HuggingFace Spaces（免费、公开、Gradio 原生） |
| 企业内网 | `docker run -p 7860:7860 voice-analyzer` |

### 6.6 成本估算（免费额度内）

| 项 | 免费额度 | 30 min + 100 kw 消耗 | 备注 |
|---|---|---|---|
| Groq Whisper-large-v3-turbo | ~28800 秒/日 | 1800 秒 | 单日可跑 16 次 |
| Gemini 2.5 Flash | 1500 请求/日 | ~9 次调用 | 单日可跑 150+ 次 |

Demo 场景完全在免费额度内。

---

## 7. 风险与缓解

| # | 风险 | 影响 | 缓解 |
|---|---|---|---|
| 1 | ASR 错字导致 Precision 漏判 | 中 | 编辑距离容错 + Semantic 兜底 |
| 2 | LLM 幻觉编造 evidence | 高 | 强制 verbatim quote + 系统回验 |
| 3 | LLM 输出格式漂移 | 中 | `response_schema` + 解析失败重试 + 批次隔离 |
| 4 | 长音频上下文过长 | 中 | 分段 transcript + 召回优化控制在 ≤8K tokens/批 |
| 5 | 免费 API 限流 | 低 | 并发限制 + 指数退避 + 本地 Whisper 兜底 |
| 6 | 小语种 ASR 精度不均 | 中 | Semantic 弥补 |
| 7 | 关键词歧义 | 中 | 保守优先 + 置信度阈值 0.5 |
| 8 | Demo 被滥用（成本 / 隐私） | 中 | Spaces 天然限流；不留存音频；README 明确声明 |
| 9 | 成本失控 | 低 | 预估 token + 免费额度用尽降级到本地 |
| 10 | 测试集偏差 | 中 | 双人标注 SOP + 开放社区 PR 修正 |

---

## 8. 分阶段迭代路径

**MVP（第 1~2 周）**
- ASR + Precision + Semantic + Gradio UI + 4 种导出
- Case 01/02 + 单元测试
- 部署到 HuggingFace Spaces

**V1（第 3~4 周）**
- 补齐 Case 03~06
- 召回优化 + 缓存
- HTML 报告可视化增强（时间戳跳转音频）

**V2（未来展望，不在本 spec 范围）**
- 说话人分离（pyannote）
- 实时流式分析
- 关键词分组 / 权重
- 半自动扩充 ground truth
- 企业级：多租户 / 审计日志 / 私有化部署包

---

## 9. 开源与授权

- **协议**：MIT
- **README**：中英双语，含快速开始、免费 API key 申请指引、隐私声明
- **样例音频**：`assets/demo.mp3` 放一段公开 CC 授权音频，UI 一键载入

---

## 10. 交付物清单

设计文档定稿后，实现阶段需要产出：

1. **代码仓库**：`voice-keyword-analyzer/`，按 §6.1 结构
2. **可运行 Demo**：本地 + HuggingFace Spaces 公开链接
3. **测试数据集**：`tests/data/cases/` 6 个 case + ground truth
4. **评估报告**：`docs/eval/2026-07-17-baseline.md`，含 F1、混淆矩阵、失败案例分析
5. **README**：中英双语，含快速开始和 API key 申请指引
6. **Docker 镜像**：`Dockerfile` 一键部署

---

## 附录 A：Normalizer 规范化规则

```python
def normalize(text: str) -> str:
    # 1. Unicode NFKC 归一化（全半角、兼容字符）
    text = unicodedata.normalize("NFKC", text)
    # 2. 简繁转 → 简体（OpenCC t2s）
    text = opencc_t2s.convert(text)
    # 3. 大小写 → 小写
    text = text.lower()
    # 4. 中英之间空格 / 多空格 → 单空格
    text = re.sub(r"\s+", " ", text)
    # 5. 标点：中文标点 → 英文对应；移除末尾标点
    text = translate_punct(text)
    # 6. 阿拉伯数字保留原样（不转汉字，避免误判）
    return text.strip()
```

## 附录 B：LLM Structured Output Schema（Gemini 兼容）

```python
SEMANTIC_RESPONSE_SCHEMA = {
    "type": "object",
    "required": ["results"],
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["idx", "keyword", "mentioned", "confidence", "evidence"],
                "properties": {
                    "idx": {"type": "integer"},
                    "keyword": {"type": "string"},
                    "mentioned": {"type": "boolean"},
                    "confidence": {"type": "number"},
                    "evidence": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["seg_idx", "quote", "reason"],
                            "properties": {
                                "seg_idx": {"type": "integer"},
                                "quote": {"type": "string"},
                                "reason": {"type": "string"}
                            }
                        }
                    }
                }
            }
        }
    }
}
```

## 附录 C：翻译 Prompt（关键词批量预翻译）

```text
Translate each keyword below to {target_language}. Keep translations SHORT and
NATURAL (as one would say it in that language, not word-for-word). Preserve
proper nouns and technical acronyms (like "AI", "CRM", "API") as-is when
they're commonly used untranslated.

Return JSON: {"translations": ["...", "...", ...]} — same length and order.

Keywords:
{keywords_json}
```

---

**文档结束。**
