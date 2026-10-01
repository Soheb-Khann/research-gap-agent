# File: app.py
```python
import streamlit as st
import tempfile, os, sys
from pathlib import Path
from src.ingestion.embedder import reset_collection
import re
import io


st.set_page_config(page_title="Research Gap Agent", page_icon="🔬")
st.title("🔬 Research Gap Agent")

uploaded = st.file_uploader("Upload PDFs", type=["pdf"], accept_multiple_files=True)

if st.button("▶ Run Pipeline", type="primary", disabled=not uploaded):

    # Save uploads to temp dir
    tmp_dir = tempfile.mkdtemp()
    pdf_paths = []
    for uf in uploaded:
        dest = os.path.join(tmp_dir, uf.name)
        with open(dest, "wb") as f:
            f.write(uf.getbuffer())
        pdf_paths.append(dest)

    # Add project root so src.* imports work
    root = Path(__file__).parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from src.graph.orchestrator import build_graph

    with st.status("Running pipeline...", expanded=True) as status:
        st.write("🧹 Clearing previous session data...")
        reset_collection() 
        st.write("⏳ Step 1/5 — Ingesting and embedding PDFs...")
        st.write("⏳ Step 2/5 — Summarising each paper (this takes the longest)...")
        st.write("⏳ Step 3/5 — Running cross-paper analysis...")
        st.write("⏳ Step 4/5 — Identifying research gaps...")
        st.write("⏳ Step 5/5 — Generating report...")
        graph = build_graph()
        result = graph.invoke({
            "pdf_paths": pdf_paths,
            "chunks": [], "summaries": [], "analysis": {},
            "gaps": [], "final_report": "", "error": ""
        })
        if result.get("error"):
            status.update(label="❌ Pipeline failed", state="error")
            st.error(result["error"])
            st.stop()
        status.update(label="✅ Done!", state="complete")
    st.session_state["result"] = result

if "result" in st.session_state:
    result    = st.session_state["result"]
    gaps      = result.get("gaps", [])
    summaries = result.get("summaries", [])
    report    = result.get("final_report", "")

    # Stats
    st.divider()
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Papers analysed", len(summaries))
    col_b.metric("Gaps identified", len(gaps))
    col_c.metric("High severity",   sum(1 for g in gaps if g.get("severity") == "high"))

    # Report
    st.divider()
    st.markdown(report)
    st.divider()

    # Downloads
    col1, col2 = st.columns(2)

    with col1:
        st.download_button(
            "⬇ Download Markdown",
            data=report,
            file_name="research_gap_report.md",
            mime="text/markdown",
            use_container_width=True
        )

    with col2:
        try:
            from docx import Document

            doc = Document()
            for line in report.split("\n"):
                line = line.rstrip()
                if   line.startswith("# "):    doc.add_heading(line[2:], 1)
                elif line.startswith("## "):   doc.add_heading(line[3:], 2)
                elif line.startswith("### "):  doc.add_heading(line[4:], 3)
                elif line.startswith("#### "): doc.add_heading(line[5:], 4)
                elif line.startswith("- "):    doc.add_paragraph(line[2:], style="List Bullet")
                elif line == "---":            pass
                elif line:
                    clean = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
                    clean = re.sub(r"_(.*?)_",       r"\1", clean)
                    clean = clean.lstrip("> ")
                    if clean.strip():
                        doc.add_paragraph(clean)

            buf = io.BytesIO()
            doc.save(buf)

            st.download_button(
                "⬇ Download Word (.docx)",
                data=buf.getvalue(),
                file_name="research_gap_report.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                use_container_width=True
            )
        except ImportError:
            st.info("Install `python-docx` to enable Word export.")

    # Allow user to clear and start fresh
    if st.button("🔄 Analyse new papers"):
        del st.session_state["result"]
        st.rerun()```

# File: src/feature/cross_paper/__init__.py
```python
```

# File: src/feature/cross_paper/cross_paper_agent.py
```python
import json
import re
import time
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

from src.feature.cross_paper.prompts import CROSS_PAPER_PROMPT

load_dotenv()

llm = ChatGroq(model="llama-3.1-8b-instant")


def _format_summaries_for_prompt(summaries: list[dict]) -> str:
    """
    Serialises the list of summary dicts into a readable block for the LLM.
    Matches the dict structure output by summariser_agent.py:
      paper_id, title, methodology, findings, claims, limitations
    """
    lines = []
    for s in summaries:
        lines.append(f"### Paper ID: {s.get('paper_id', 'unknown')}")
        lines.append(f"Title: {s.get('title', 'unknown')}")
        lines.append(f"Methodology: {s.get('methodology', '')}")

        findings = s.get("findings", [])
        lines.append("Findings:")
        for f in findings:
            lines.append(f"  - {f}")

        claims = s.get("claims", [])
        lines.append("Claims:")
        for c in claims:
            lines.append(f"  - {c}")

        limitations = s.get("limitations", [])
        lines.append("Limitations:")
        for lim in limitations:
            lines.append(f"  - {lim}")

        lines.append("")

    return "\n".join(lines)


def run_cross_paper_agent(summaries: list[dict]) -> dict:
    """
    Compare a list of paper summary dicts (output of summarise_paper()).

    Args:
        summaries: list of dicts with keys:
                   paper_id, title, methodology, findings, claims, limitations

    Returns:
        dict with keys: contradictions, agreements, repeated_limitations, synthesis_note

    Raises:
        ValueError: if fewer than 2 summaries provided
        json.JSONDecodeError: if LLM returns malformed JSON
    """
    if len(summaries) < 2:
        raise ValueError(
            f"Cross-paper analysis needs at least 2 papers, got {len(summaries)}."
        )

    formatted = _format_summaries_for_prompt(summaries)
    prompt = CROSS_PAPER_PROMPT.format(paper_summaries=formatted)

    print(f"[cross_paper_agent] Comparing {len(summaries)} papers...")
    time.sleep(10)
    response = llm.invoke([HumanMessage(content=prompt)])
    raw = response.content

    # Strip markdown fences if model adds them — same pattern as your summariser
    raw = re.sub(r"```json|```", "", raw).strip()
    raw = re.sub(r",\s*([}\]])", r"\1", raw)  

    result = json.loads(raw)

    print(f"  [cross_paper_agent] Found {len(result.get('contradictions', []))} contradictions")
    print(f"  [cross_paper_agent] Found {len(result.get('agreements', []))} agreements")
    print(f"  [cross_paper_agent] Found {len(result.get('repeated_limitations', []))} repeated limitations")

    return result```

# File: src/feature/cross_paper/prompts.py
```python
CROSS_PAPER_PROMPT = """
You are an expert academic analyst comparing multiple research paper summaries.

Paper summaries:
{paper_summaries}

Analyse across all papers and return ONLY valid JSON, no explanation, no markdown fences:
{{
  "contradictions": [
    {{
      "topic": "short label",
      "paper_a": "paper_id",
      "paper_b": "paper_id",
      "claim_a": "what paper_a claims",
      "claim_b": "what paper_b claims that contradicts it",
      "explanation": "why these contradict"
    }}
  ],
  "agreements": [
    {{
      "topic": "short label",
      "papers": ["paper_id", "paper_id"],
      "shared_claim": "what they all agree on"
    }}
  ],
  "repeated_limitations": [
    {{
      "limitation_theme": "theme label",
      "papers": ["paper_id"],
      "frequency": 2,
      "representative_quote": "closest verbatim limitation from one paper"
    }}
  ],
  "synthesis_note": "1-2 sentence high-level takeaway from comparing these papers"
}}

Rules:
- Only include contradictions where papers make genuinely opposing claims
- Agreements need at least 2 papers
- Repeated limitations need at least 2 papers sharing the same theme
- Do NOT add anything outside the JSON
"""```

# File: src/feature/cross_paper/test_cross_paper.py
```python
import json
from pathlib import Path
from src.feature.cross_paper.cross_paper_agent import run_cross_paper_agent

# Load real summaries from your existing outputs if available
SUMMARIES_DIR = Path("src/feature/summariser/outputs/test_summaries")


def load_test_summaries() -> list[dict]:
    """Load whatever JSON summaries exist in outputs/test_summaries."""
    summaries = []
    if SUMMARIES_DIR.exists():
        for f in sorted(SUMMARIES_DIR.glob("*.json")):
            with open(f) as fp:
                summaries.append(json.load(fp))
            print(f"  Loaded: {f.name}")
    return summaries


# Fallback mock data matching your summariser's exact output schema
MOCK_SUMMARIES = [
    {
        "paper_id": "agentic_rag_survey",
        "title": "Agentic Retrieval Augmented Generation: A Survey",
        "methodology": "Systematic literature review of agentic RAG frameworks",
        "findings": [
            "Agentic RAG outperforms naive RAG on multi-hop queries",
            "Tool use is a key differentiator in agentic systems"
        ],
        "claims": [
            "Agentic RAG represents the next evolution of retrieval systems",
            "Static RAG pipelines are insufficient for complex reasoning tasks"
        ],
        "limitations": [
            "Most benchmarks are on closed-domain QA only",
            "Latency overhead of multi-agent systems not well studied"
        ]
    },
    {
        "paper_id": "tearag_framework",
        "title": "TeaRAG: A Token-Efficient Agentic RAG Framework",
        "methodology": "Proposed token efficiency metrics and ablation study on RAG pipelines",
        "findings": [
            "Token reduction of 40% with minimal accuracy loss",
            "Chunking strategy has larger impact than retrieval model choice"
        ],
        "claims": [
            "Token efficiency should be a primary metric for RAG evaluation",
            "Smaller context windows force better retrieval precision"
        ],
        "limitations": [
            "Only evaluated on closed-domain QA datasets",
            "No comparison against non-agentic baselines"
        ]
    },
    {
        "paper_id": "rag_for_llm_survey",
        "title": "Retrieval Augmented Generation for LLMs: A Survey",
        "methodology": "Taxonomy and comparative analysis of RAG approaches",
        "findings": [
            "Dense retrieval consistently outperforms sparse retrieval on open-domain QA",
            "Re-ranking significantly improves final answer quality"
        ],
        "claims": [
            "RAG is now essential infrastructure for production LLM deployments",
            "Retrieval quality is the bottleneck, not generation quality"
        ],
        "limitations": [
            "Survey coverage limited to English-language papers",
            "Latency overhead of multi-agent systems is underreported"
        ]
    }
]


if __name__ == "__main__":
    print("=== Cross-Paper Agent Test ===\n")

    # Try real summaries first, fall back to mocks
    summaries = load_test_summaries()
    if len(summaries) < 2:
        print(f"  Only {len(summaries)} real summaries found, using mock data instead.\n")
        summaries = MOCK_SUMMARIES

    result = run_cross_paper_agent(summaries)

    print("\n--- Result ---")
    print(json.dumps(result, indent=2))

    # Basic assertions
    assert "contradictions" in result, "Missing contradictions key"
    assert "agreements" in result, "Missing agreements key"
    assert "repeated_limitations" in result, "Missing repeated_limitations key"
    assert "synthesis_note" in result, "Missing synthesis_note key"
    assert isinstance(result["contradictions"], list)
    assert isinstance(result["agreements"], list)
    assert isinstance(result["repeated_limitations"], list)
    assert len(result["synthesis_note"]) > 0

    print("\n All assertions passed.")```

# File: src/feature/gap/__init__.py
```python
```

# File: src/feature/gap/gap_agent.py
```python
# src/feature/gap/gap_agent.py

import json
import time
from typing import List
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv

load_dotenv()

# ── Prompts ───────────────────────────────────────────────────────────────────

GAP_SYSTEM_PROMPT = """You are an expert research analyst specialising in identifying gaps in academic literature.
You will be given structured summaries of multiple research papers.
Your job is to identify research gaps across these papers and return them as valid JSON only.
Do not include any explanation, markdown, or text outside the JSON."""


def build_gap_prompt(summaries: List[dict], analysis: dict = None) -> str:
    summaries_text = ""
    for s in summaries:
        limitations = s.get("limitations") or ["Not stated"]
        findings    = s.get("findings")    or ["Not stated"]
        claims      = s.get("claims")      or ["Not stated"]

        summaries_text += f"""
Paper: {s.get('title', s.get('paper_id', 'Unknown'))}
Methodology: {s.get('methodology') or 'Not stated'}
Findings: {json.dumps(findings)}
Claims: {json.dumps(claims)}
Limitations: {json.dumps(limitations)}
---"""

    # ── Add cross-paper analysis context if available ─────────────────────────
    analysis_text = ""
    if analysis:
        contradictions = analysis.get("contradictions") or []
        agreements     = analysis.get("agreements")     or []
        repeated       = analysis.get("repeated_limitations") or []
        synthesis      = analysis.get("synthesis_note", "")

        analysis_text = f"""
Cross-paper analysis findings:
- Contradictions found: {json.dumps([c.get('topic') for c in contradictions])}
- Shared agreements: {json.dumps([a.get('shared_claim') for a in agreements])}
- Repeated limitations across papers: {json.dumps([r.get('limitation_theme') for r in repeated])}
- Overall synthesis: {synthesis}
"""

    return f"""Here are structured summaries of {len(summaries)} research papers:

{summaries_text}
{analysis_text}
Identify the most important research gaps across ALL these papers combined.
Classify each gap into one of these three categories:
- methodology: gaps in research design, experimental approach, or evaluation methods
- data: gaps in datasets — language coverage, domain diversity, realism, availability
- theory: gaps in conceptual understanding or untested theoretical claims

Return a JSON array. Each item must have exactly these fields:
{{
  "gap": "clear one-sentence description of the gap",
  "category": "methodology | data | theory",
  "severity": "high | medium | low",
  "evidence": ["direct quote or paraphrase from a paper limitation or finding that supports this gap"],
  "papers_affected": ["paper title or paper_id that exhibits this gap"],
  "suggested_future_work": "one sentence on how this gap could be addressed"
}}

Return ONLY the JSON array. No explanation, no markdown, no text outside the array."""


# ── Scoring ───────────────────────────────────────────────────────────────────

def score_and_rank(gaps: List[dict], total_papers: int) -> List[dict]:
    """
    Adds frequency_score and priority_score to each gap, then sorts.

    priority_score = severity_weight × frequency
    This means a high-severity gap appearing in 3/5 papers
    ranks above a low-severity gap appearing in 5/5 papers.
    """
    severity_weight = {"high": 3, "medium": 2, "low": 1}

    for gap in gaps:
        affected  = gap.get("papers_affected") or []
        frequency = len(affected) / total_papers if total_papers > 0 else 0
        weight    = severity_weight.get(gap.get("severity", "low"), 1)

        gap["frequency_score"] = round(frequency, 2)
        gap["priority_score"]  = round(weight * frequency, 2)

    gaps.sort(key=lambda g: g["priority_score"], reverse=True)
    return gaps


# ── Main entry point ──────────────────────────────────────────────────────────

def run_gap_agent(summaries: List[dict], analysis: dict = None) -> List[dict]:
    """
    Takes List[dict] from summarise_node.
    Each dict must have: paper_id, title, methodology, findings, claims, limitations.
    Returns ranked list of gap dicts.
    """
    if not summaries:
        print("[gap_agent] No summaries provided, returning empty gaps")
        return []

    print(f"[gap_agent] Analysing {len(summaries)} summaries...")

    llm    = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
    prompt = build_gap_prompt(summaries, analysis)   # ← pass analysis through
    time.sleep(2.5)

    response = llm.invoke([
        SystemMessage(content=GAP_SYSTEM_PROMPT),
        HumanMessage(content=prompt)
    ])

    # ── Parse JSON, strip markdown fences defensively ─────────────────────────
    raw = response.content.strip()
    if "```" in raw:
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    try:
        gaps = json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"[gap_agent] ❌ JSON parse failed: {e}")
        print(f"[gap_agent] Raw response (first 500 chars):\n{response.content[:500]}")
        return []

    print(f"[gap_agent] Extracted {len(gaps)} gaps before scoring")

    gaps = score_and_rank(gaps, total_papers=len(summaries))

    if gaps:
        print(f"[gap_agent] Top gap: '{gaps[0]['gap'][:80]}'")

    return gaps```

# File: src/feature/gap/test_gap_agent.py
```python
# src/feature/gap/test_gap_agent.py

import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.feature.gap.gap_agent import run_gap_agent

MOCK_PATH = Path(__file__).parent / "test_summaries.json"

def test_gap_agent():
    summaries = json.loads(MOCK_PATH.read_text())
    gaps      = run_gap_agent(summaries)

    print(f"\n{'='*60}")
    print(f"Found {len(gaps)} gaps (ranked by priority):")
    print(f"{'='*60}\n")

    for i, g in enumerate(gaps, 1):
        print(f"[{i}] [{g['category'].upper()}] severity={g['severity']} | "
              f"frequency={g['frequency_score']} | priority={g['priority_score']}")
        print(f"     GAP:         {g['gap']}")
        print(f"     PAPERS:      {g['papers_affected']}")
        print(f"     FUTURE WORK: {g['suggested_future_work']}")
        print()

    # ── Assertions ────────────────────────────────────────────────────────────
    assert len(gaps) > 0,  "No gaps returned"

    for g in gaps:
        assert "gap"                   in g, f"Missing 'gap' key in: {g}"
        assert "category"              in g, f"Missing 'category' key"
        assert "severity"              in g, f"Missing 'severity' key"
        assert "papers_affected"       in g, f"Missing 'papers_affected' key"
        assert "suggested_future_work" in g, f"Missing 'suggested_future_work' key"
        assert "priority_score"        in g, f"Missing 'priority_score' key"
        assert g["category"] in ("methodology", "data", "theory"), \
            f"Invalid category: {g['category']}"
        assert g["severity"] in ("high", "medium", "low"), \
            f"Invalid severity: {g['severity']}"

    # Sorted correctly
    scores = [g["priority_score"] for g in gaps]
    assert scores == sorted(scores, reverse=True), "Gaps not sorted by priority_score"

    print("✅ test_gap_agent passed")

if __name__ == "__main__":
    test_gap_agent()```

# File: src/feature/rag/__init__.py
```python
"""RAG loop: retrieve from ChromaDB → generate answer via LLM."""```

# File: src/feature/rag/prompts.py
```python
RAG_SYSTEM_PROMPT = """You are a research assistant analysing a set of academic papers.
Answer the user's question using ONLY the context chunks provided below.
Always cite the source paper and page number for every claim you make.
If the context does not contain enough information to answer, say so explicitly — do not guess or hallucinate."""

def build_rag_prompt(question: str, chunks: list[dict]) -> str:
    """
    Builds the user-facing prompt by injecting retrieved chunks as context.

    Args:
        question: The question to answer.
        chunks:   List of dicts with keys: text, source, page, similarity_score.

    Returns:
        Formatted prompt string ready to send to the LLM.
    """
    if not chunks:
        return f"""No relevant context was retrieved from the papers.

Question: {question}

Answer: I was unable to find relevant information in the ingested papers to answer this question."""

    context_str = "\n\n".join([
        f"[Source: {c['source']} | Page: {c['page']} | Relevance: {c['similarity_score']}]\n{c['text']}"
        for c in chunks
    ])

    return f"""Context retrieved from research papers:

{context_str}

---
Question: {question}

Answer (cite source and page for every claim):"""```

# File: src/feature/rag/rag_agent.py
```python
import time

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv

from src.ingestion.embedder import retrieve
from src.feature.rag.prompts import RAG_SYSTEM_PROMPT, build_rag_prompt

load_dotenv()

# ── Core RAG function — this is what the orchestrator nodes will call ─────────
def run_rag(question: str, n_results: int = 5) -> dict:
    """
    Retrieves relevant chunks from ChromaDB and generates an LLM answer.

    Args:
        question:  Natural language query about the ingested research papers.
        n_results: Number of chunks to retrieve (default 5).

    Returns:
        {
            "question":         str,
            "retrieved_chunks": list[dict],   # text, source, page, similarity_score
            "answer":           str,
            "sources":          list[str]      # unique source filenames
        }
    """
    # Step 1: Retrieve
    chunks = retrieve(
        query=question,
        collection_name="research_papers",
        n_results=n_results
    )
    unique_sources = list({c["source"] for c in chunks})
    print(f"[run_rag] Retrieved {len(chunks)} chunks from: {unique_sources}")

    # Step 2: Generate
    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0)
    prompt = build_rag_prompt(question, chunks)
    time.sleep(2.5)
    response = llm.invoke([
        SystemMessage(content=RAG_SYSTEM_PROMPT),
        HumanMessage(content=prompt)
    ])
    print(f"[run_rag] Answer generated ({len(response.content)} chars)")

    return {
        "question":         question,
        "retrieved_chunks": chunks,
        "answer":           response.content,
        "sources":          unique_sources
    }


# ── Quick manual test ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    result = run_rag("What are the main research gaps in these papers?")
    print("\nANSWER:\n", result["answer"])
    print("\nSOURCES:", result["sources"])```

# File: src/feature/rag/test_rag.py
```python
"""
CLI test for the RAG loop.
Run from project root: python test_rag.py
"""

from src.feature.rag.rag_agent import run_rag

TEST_QUESTIONS = [
    "What are the main research gaps identified across these papers?",
    "What methodologies are most commonly used in these studies?",
    "What limitations do the authors acknowledge?",
    "Are there any contradictions between findings of different papers?",
    "What datasets are referenced across these studies?",
]

if __name__ == "__main__":
    print("=" * 60)
    print("RAG LOOP TEST")
    print("=" * 60)

    passed = 0
    failed = 0

    for i, q in enumerate(TEST_QUESTIONS, 1):
        print(f"\n[Q{i}] {q}")
        try:
            result = run_rag(q)

            # Basic validation
            assert result["answer"],           "answer is empty"
            assert result["sources"],          "no sources returned"
            assert result["retrieved_chunks"], "no chunks retrieved"

            print(f"  SOURCES : {result['sources']}")
            print(f"  CHUNKS  : {len(result['retrieved_chunks'])} retrieved")
            print(f"  ANSWER  :\n{result['answer']}")
            passed += 1

        except AssertionError as e:
            print(f"  ❌ FAILED — {e}")
            failed += 1
        except Exception as e:
            print(f"  ❌ ERROR  — {e}")
            failed += 1

        print("-" * 60)

    print(f"\nRESULT: {passed}/{len(TEST_QUESTIONS)} passed", "✅" if failed == 0 else "❌")```

# File: src/feature/report/__init__.py
```python
```

# File: src/feature/report/report_agent.py
```python
from typing import List
from datetime import datetime


def build_report(gaps: List[dict], summaries: List[dict], analysis: dict) -> str:
    """
    Generates a structured Markdown report from gaps, summaries, and analysis.
    Pure formatting — no LLM call needed, the hard thinking already happened upstream.
    """
    now          = datetime.now().strftime("%Y-%m-%d %H:%M")
    paper_titles = [s.get("title", s.get("paper_id", "Unknown")) for s in summaries]

    # ── Header ────────────────────────────────────────────────────────────────
    lines = [
        "# Research Gap Analysis Report",
        f"\n_Generated: {now}_\n",
        "---\n",
        "## Papers Analysed\n",
    ]
    for i, title in enumerate(paper_titles, 1):
        lines.append(f"{i}. {title}")

    # ── Stats ─────────────────────────────────────────────────────────────────
    high   = sum(1 for g in gaps if g.get("severity") == "high")
    medium = sum(1 for g in gaps if g.get("severity") == "medium")
    low    = sum(1 for g in gaps if g.get("severity") == "low")

    cat_counts = {}
    for g in gaps:
        cat = g.get("category", "unknown")
        cat_counts[cat] = cat_counts.get(cat, 0) + 1

    cat_summary = " · ".join(f"{v} {k}" for k, v in cat_counts.items())

    lines += [
        "\n---\n",
        "## Summary\n",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Papers analysed | {len(summaries)} |",
        f"| Total gaps found | {len(gaps)} |",
        f"| High severity | {high} |",
        f"| Medium severity | {medium} |",
        f"| Low severity | {low} |",
        f"| By category | {cat_summary} |",
    ]

    # ── Cross-paper analysis ──────────────────────────────────────────────────
    if analysis:
        contradictions = analysis.get("contradictions")       or []
        agreements     = analysis.get("agreements")           or []
        repeated       = analysis.get("repeated_limitations") or []
        synthesis      = analysis.get("synthesis_note",       "")

        lines += ["\n---\n", "## Cross-Paper Analysis\n"]

        if synthesis:
            lines += [f"> {synthesis}\n"]

        if agreements:
            lines.append("### Agreements Across Papers\n")
            for a in agreements:
                papers = ", ".join(a.get("papers", []))
                lines.append(f"- **{a.get('topic', '')}**: {a.get('shared_claim', '')}  ")
                lines.append(f"  _{papers}_\n")

        if contradictions:
            lines.append("### Contradictions & Tensions\n")
            for c in contradictions:
                lines.append(f"- **{c.get('topic', '')}**")
                lines.append(f"  - _{c.get('paper_a', '')}_: {c.get('claim_a', '')}")
                lines.append(f"  - _{c.get('paper_b', '')}_: {c.get('claim_b', '')}")
                if c.get('explanation'):
                    lines.append(f"  - 💡 {c.get('explanation')}\n")

        if repeated:
            lines.append("### Shared Limitations Across Papers\n")
            for r in repeated:
                papers = ", ".join(r.get("papers", []))
                lines.append(f"- **{r.get('limitation_theme', '')}** "
                             f"(appears in {r.get('frequency', '?')} papers)")
                lines.append(f"  _{papers}_\n")

    # ── Gaps by category ──────────────────────────────────────────────────────
    lines += ["\n---\n", "## Research Gaps\n"]

    SEVERITY_EMOJI = {"high": "🔴", "medium": "🟡", "low": "🟢"}

    for category in ["methodology", "data", "theory"]:
        cat_gaps = [g for g in gaps if g.get("category") == category]
        if not cat_gaps:
            continue

        lines.append(f"### {category.title()} Gaps\n")

        for i, gap in enumerate(cat_gaps, 1):
            severity    = gap.get("severity", "low")
            emoji       = SEVERITY_EMOJI.get(severity, "⚪")
            score       = gap.get("priority_score", 0)
            papers      = gap.get("papers_affected") or []
            evidence    = gap.get("evidence")         or []
            future_work = gap.get("suggested_future_work", "")

            lines.append(f"#### {i}. {gap.get('gap', 'No description')}\n")
            lines.append(f"{emoji} **Severity:** {severity.title()} · "
                        f"**Priority score:** {score} · "
                        f"**Frequency:** {gap.get('frequency_score', 0)}\n")

            if papers:
                lines.append(f"**Appears in:** {', '.join(papers)}\n")

            if evidence:
                lines.append("**Evidence:**\n")
                for e in evidence:
                    lines.append(f"> {e}\n")

            if future_work:
                lines.append(f"**Suggested future work:** {future_work}\n")

    # ── Footer ────────────────────────────────────────────────────────────────
    lines += [
        "---\n",
        "_This report was generated automatically by the Research Gap Agent._  ",
        "_All findings should be verified by a domain expert before use._"
    ]

    return "\n".join(lines)```

# File: src/feature/summariser/__init__.py
```python
```

# File: src/feature/summariser/prompts.py
```python
CHUNK_SUMMARY_PROMPT = """
You are reading an excerpt from a research paper.
Extract only what is clearly present in this text.

Text:
{chunk_text}

Respond in this exact format:
METHODOLOGY: <one sentence or 'not mentioned'>
FINDINGS: <bullet points or 'not mentioned'>
CLAIMS: <bullet points or 'not mentioned'>
LIMITATIONS: <bullet points or 'not mentioned'>
"""

FINAL_SUMMARY_PROMPT = """
You are consolidating partial summaries of a research paper into one structured JSON output.

Partial summaries from different sections of the paper:
{partial_summaries}

Return ONLY valid JSON, no explanation, no markdown fences:
{{
  "methodology": "single consolidated string",
  "findings": ["finding 1", "finding 2"],
  "claims": ["claim 1", "claim 2"],
  "limitations": ["limitation 1", "limitation 2"]
}}

Rules:
- Merge duplicates, keep unique points only
- If a field has nothing across all summaries, use an empty list [] or empty string ""
- Do NOT add anything outside the JSON
"""```

# File: src/feature/summariser/summariser_agent.py
```python
import json
import re
import time
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv

from src.ingestion.embedder import retrieve, retrieve_by_source
from src.feature.summariser.prompts import CHUNK_SUMMARY_PROMPT, FINAL_SUMMARY_PROMPT


load_dotenv()

llm = ChatGroq(model="llama-3.1-8b-instant")


def _get_chunks_for_paper(paper_id: str) -> list[dict]:
    """
    Pulls chunks for a specific paper using metadata filtering.
    paper_id must match the 'source' field stored in ChromaDB (i.e. the filename).
    """
    results = retrieve_by_source(
        source=paper_id,    # e.g. 'retrieval_augmented_generation_for_llm_a_survey.pdf'
        query="methodology findings results limitations conclusions",
        n_results=30
    )
    return results


def _summarise_chunks(chunks: list[str]) -> list[str]:
    """Map step: summarise each chunk individually."""
    partial_summaries = []

    for i, chunk in enumerate(chunks):
        prompt = CHUNK_SUMMARY_PROMPT.format(chunk_text=chunk)
        time.sleep(2.5)
        response = llm.invoke([HumanMessage(content=prompt)])
        partial_summaries.append(response.content)
        print(f"  [summariser] chunk {i+1}/{len(chunks)} done")

    return partial_summaries


def _consolidate_summaries(partial_summaries: list[str]) -> dict:
    """Reduce step: merge all partial summaries into one structured JSON."""
    combined = "\n\n---\n\n".join(partial_summaries)
    prompt = FINAL_SUMMARY_PROMPT.format(partial_summaries=combined)
    time.sleep(2.5)
    response = llm.invoke([HumanMessage(content=prompt)])
    raw = response.content

    # Strip markdown fences
    raw = re.sub(r"```json|```", "", raw).strip()

    # Fix trailing commas before ] or } (invalid JSON but common LLM mistake)
    raw = re.sub(r",\s*([}\]])", r"\1", raw)

    return json.loads(raw)


def summarise_paper(paper_id: str, title: str) -> dict:
    """
    Full map-reduce summarisation for one paper.
    Returns structured dict ready to be saved as JSON.
    """
    print(f"\n[summariser] Starting: {title}")

    chunks = _get_chunks_for_paper(paper_id)

    if not chunks:
        print(f"  [summariser] WARNING: No chunks found for {paper_id}")
        return {
            "paper_id": paper_id,
            "title": title,
            "methodology": "",
            "findings": [],
            "claims": [],
            "limitations": []
        }

    partial_summaries = _summarise_chunks(chunks)
    summary = _consolidate_summaries(partial_summaries)

    summary["paper_id"] = paper_id
    summary["title"] = title

    print(f"  [summariser] Done: {title}")
    return summary


def save_summaries(summaries: list[dict], output_dir: str = "outputs/summaries"):
    """Save each paper summary as its own JSON file."""
    import os
    os.makedirs(output_dir, exist_ok=True)

    for s in summaries:
        path = os.path.join(output_dir, f"{s['paper_id']}.json")
        with open(path, "w") as f:
            json.dump(s, f, indent=2)
        print(f"  [summariser] Saved: {path}")```

# File: src/feature/summariser/test_summariser.py
```python
import json
from src.feature.summariser.summariser_agent import summarise_paper, save_summaries


# ── change these to match a real paper_id in your ChromaDB ──────────────────
TEST_PAPER_ID = "paper_001"
TEST_TITLE    = "Test Paper One"
# ────────────────────────────────────────────────────────────────────────────


def test_structure():
    """Check all required keys exist and have correct types."""
    result = summarise_paper(TEST_PAPER_ID, TEST_TITLE)

    print("\n=== RAW OUTPUT ===")
    print(json.dumps(result, indent=2))

    assert "paper_id"     in result,               "Missing paper_id"
    assert "title"        in result,               "Missing title"
    assert "methodology"  in result,               "Missing methodology"
    assert "findings"     in result,               "Missing findings"
    assert "claims"       in result,               "Missing claims"
    assert "limitations"  in result,               "Missing limitations"

    assert isinstance(result["methodology"],  str),  "methodology should be a string"
    assert isinstance(result["findings"],     list), "findings should be a list"
    assert isinstance(result["claims"],       list), "claims should be a list"
    assert isinstance(result["limitations"],  list), "limitations should be a list"

    print("\n✅ Structure test passed")
    return result


def test_save():
    """Check the JSON file actually gets written to disk."""
    import os
    result = summarise_paper(TEST_PAPER_ID, TEST_TITLE)
    save_summaries([result], output_dir="src/summariser/outputs/test_summaries")

    expected_path = f"src/summariser/outputs/test_summaries/{TEST_PAPER_ID}.json"
    assert os.path.exists(expected_path), f"File not found: {expected_path}"

    with open(expected_path) as f:
        loaded = json.load(f)

    assert loaded["paper_id"] == TEST_PAPER_ID, "paper_id mismatch in saved file"
    print(f"\n✅ Save test passed — file at {expected_path}")


if __name__ == "__main__":
    test_structure()
    test_save()```

# File: src/graph/orchestrator.py
```python
from pathlib import Path
from typing import TypedDict, List
from langgraph.graph import StateGraph, END
# from src.feature.rag.rag_agent import run_rag
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# ingestion
from src.ingestion.pdf_extractor import extract_pdf   
from src.ingestion.text_cleaner import clean_pages
from src.ingestion.chunker import chunk_by_paragraphs, chunk_with_overlap
from src.ingestion.embedder import embed_and_store, list_sources

# agent imports
from src.feature.summariser.summariser_agent import summarise_paper
from src.feature.gap.gap_agent import run_gap_agent
from src.feature.report.report_agent import build_report




# STATE - this state is shared across all nodes in the graph. Each node can read and write to this state.
class AgentState(TypedDict):
    pdf_paths: List[str]        # input: paths to uploaded PDFs
    chunks: List[dict]          # output of ingestion node
    summaries: List[dict]       # output of summarisation node
    analysis: dict              # output of cross-paper analysis node
    gaps: List[dict]            # output of gap finder node
    final_report: str           # output of report generator node
    error: str                  # populated if any node fails


# NODES - these are nodes of the graph, each representing a step in the pipeline. Each node takes the current state as input and returns an updated state.

def ingest_node(state: AgentState) -> dict:
    """
    Stage 1: Load PDFs, detect layout, extract text
    Stage 2: Clean pages
    Stage 3: Chunk (paragraph-first, overlap fallback)
    Stage 4: Embed and store in ChromaDB
    """
    pdf_paths = state.get("pdf_paths") or []
    print(f"[ingest_node] Received {len(pdf_paths)} PDF(s)")

    if not pdf_paths:
        return {"error": "No PDF paths provided."}

    all_chunks = []
    next_chunk_id = 0

    try:
        for pdf_path in pdf_paths:
            print(f"[ingest_node] Processing: {pdf_path}")

            # Stage 1: layout-aware extraction
            pages, layout = extract_pdf(pdf_path)
            print(f"[ingest_node]   → layout={layout}, pages={len(pages)}")

            # Stage 2: clean
            cleaned = clean_pages(pages)
            print(f"[ingest_node]   → cleaned pages={len(cleaned)}")

            if not cleaned:
                print(f"[ingest_node]   ⚠ No content after cleaning, skipping {pdf_path}")
                continue
            # Stage 3: chunk
            chunks = chunk_by_paragraphs(cleaned, min_length=100, max_length=1500)
            if not chunks:
                print(f"[ingest_node]   ⚠ Paragraph chunking produced nothing, falling back to overlap")
                chunks = chunk_with_overlap(cleaned, chunk_size=512, overlap=64)
            # Reassign chunk IDs to be globally unique across all PDFs
            for c in chunks:
                c["chunk_id"] = next_chunk_id
                next_chunk_id += 1
                all_chunks.append(c)
            print(f"[ingest_node]   → chunks={len(chunks)}")
        if not all_chunks:
            return {"error": "Ingestion produced no chunks. Check PDF paths or content."}

        # Stage 4: embed and store
        print(f"[ingest_node] Total chunks across all PDFs: {len(all_chunks)}")
        embed_and_store(all_chunks)

        return {"chunks": all_chunks}
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"error": str(e)}


def summarise_node(state: AgentState) -> dict:
    """
    Summarises each paper by retrieving its chunks from ChromaDB by source filename.
    """
    chunks = state.get("chunks") or []

    # Get unique source filenames from the chunks stored in state
    sources = list({c["source"] for c in chunks})
    print(f"[summarise_node] Summarising {len(sources)} papers: {sources}")

    summaries = []
    for source in sources:
        summary = summarise_paper(
            paper_id=source,               # filename IS the paper_id
            title=source.replace("_", " ").replace(".pdf", "").title()
        )
        summaries.append(summary)

    if not summaries:
        return {"error": "Summarisation produced no output."}

    return {"summaries": summaries}


def analyse_node(state: AgentState) -> dict:
    """Compares summaries: finds contradictions, agreements, repeated limits."""
    from src.feature.cross_paper.cross_paper_agent import run_cross_paper_agent

    summaries = state.get("summaries", [])
    print(f"[analyse_node] Analysing {len(summaries)} summaries")

    if len(summaries) < 2:
        return {"error": f"Need at least 2 paper summaries for cross-paper analysis, got {len(summaries)}."}

    try:
        result = run_cross_paper_agent(summaries)
        return {"analysis": result}
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"error": f"Cross-paper agent failed: {e}"}


def gap_finder_node(state: AgentState) -> dict:
    summaries = state.get("summaries") or []
    analysis  = state.get("analysis")  or {}   # ← pull analysis from state

    if not summaries:
        return {"error": "No summaries in state — cannot run gap agent."}

    print(f"[gap_finder_node] Running gap analysis on {len(summaries)} paper summaries")

    try:
        gaps = run_gap_agent(summaries, analysis)   # ← pass it through
        if not gaps:
            return {"error": "Gap agent returned no gaps."}
        print(f"[gap_finder_node] Found {len(gaps)} gaps")
        return {"gaps": gaps}
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"error": str(e)}
    

def report_node(state: AgentState) -> dict:
    """Generates the final structured Markdown report."""
    gaps      = state.get("gaps")      or []
    summaries = state.get("summaries") or []
    analysis  = state.get("analysis")  or {}

    print(f"[report_node] Generating report — {len(gaps)} gaps across {len(summaries)} papers")

    try:
        report = build_report(gaps, summaries, analysis)
        return {"final_report": report}
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"error": str(e)}


def error_node(state: AgentState) -> dict:
    """Handles errors from any node."""
    print(f"[error_node] Error caught: {state.get('error')}")
    return {"final_report": f"Pipeline failed: {state.get('error')}"}


# CONDITIONAL EDGE - this is a conditional edge where the agent checks for errors after each major step. If an error is found, it transitions to the error handling node; otherwise, it continues to the next step. 

def check_for_errors(state: AgentState) -> str:
    """After each major step, check if an error occurred."""
    if state.get("error"):
        return "handle_error"
    return "continue"


# BUILD THE GRAPH - this function constructs the graph by registering nodes, defining edges, and setting the entry point. It returns a compiled StateGraph ready for execution.

def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    # Register nodes - each node is added to the graph with a unique name
    graph.add_node("ingest",        ingest_node)
    graph.add_node("summarise",     summarise_node)
    graph.add_node("analyse",       analyse_node)
    graph.add_node("find_gaps",     gap_finder_node)
    graph.add_node("generate_report", report_node)
    graph.add_node("handle_error",  error_node)

    # Entry point - this is the first node that will be executed when the graph is invoked
    graph.set_entry_point("ingest")

    # Edges with error checking between each major step
    graph.add_conditional_edges(
        "ingest",
        check_for_errors,
        {"continue": "summarise", "handle_error": "handle_error"},
    )
    graph.add_conditional_edges(
        "summarise",
        check_for_errors,
        {"continue": "analyse", "handle_error": "handle_error"},
    )
    graph.add_conditional_edges(
        "analyse",
        check_for_errors,
        {"continue": "find_gaps", "handle_error": "handle_error"},
    )
    graph.add_conditional_edges(
        "find_gaps",
        check_for_errors,
        {"continue": "generate_report", "handle_error": "handle_error"},
    )
    graph.add_conditional_edges(
        "generate_report",
        check_for_errors,
        {"continue": END, "handle_error": "handle_error"},
    )
    graph.add_edge("handle_error", END)

    return graph.compile()


# RUNNER


def collect_pdfs(args) -> list:
    """
    Accept any mix of:
      - individual PDF files  →  paper1.pdf paper2.pdf
      - a folder              →  papers/
      - no args: defaults to ./test_pdfs/
    Returns a flat list of PDF path strings.
    """
    pdfs = []
    
    # If no args provided, use default test_pdfs folder
    if not args:
        args = ["test_pdfs"]
    
    for arg in args:
        p = Path(arg)
        if p.is_dir():
            found = sorted(p.glob("*.pdf"))
            if not found:
                print(f"  ⚠  No PDFs found in folder: {p}")
            pdfs.extend([str(pdf) for pdf in found])
        elif p.suffix.lower() == ".pdf":
            if p.exists():
                pdfs.append(str(p))
            else:
                print(f"  ⚠  File not found, skipping: {p}")
        else:
            print(f"  ⚠  Not a PDF, skipping: {p}")
    return pdfs

if __name__ == "__main__":
    import os
    app = build_graph()

    initial_state = {
        "pdf_paths":    collect_pdfs(sys.argv[1:]),
        "chunks":       [],
        "summaries":    [],
        "analysis":     {},
        "gaps":         [],
        "final_report": "",
        "error":        ""
    }

    result = app.invoke(initial_state)

    report = result.get("final_report", "")
    print("\n── Final Report ──")
    print(report)

    # Save to disk
    os.makedirs("outputs", exist_ok=True)
    out_path = "outputs/report.md"
    with open(out_path, "w") as f:
        f.write(report)
    print(f"\n✅ Report saved to {out_path}")```

# File: src/ingestion/__init__.py
```python
# src/ingestion/__init__.py
from .pdf_extractor import extract_pdf, extract_text_from_pdf, extract_text_by_blocks, detect_columns
from .text_cleaner  import clean_text, clean_pages
from .chunker       import chunk_by_paragraphs, chunk_with_overlap

__all__ = [
    "extract_pdf",
    "extract_text_from_pdf",
    "extract_text_by_blocks",
    "detect_columns",
    "clean_text",
    "clean_pages",
    "chunk_by_paragraphs",
    "chunk_with_overlap",
]```

# File: src/ingestion/chunker.py
```python
# ingestion/chunker.py
import re
from typing import List, Dict


# ── Sentence boundary splitter ─────────────────────────────────────────────────
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _split_at_sentences(text: str, max_length: int) -> List[str]:
    """
    Break a paragraph that exceeds max_length into sub-chunks at sentence
    boundaries. If a single sentence is itself longer than max_length it is
    kept whole (hard split avoided to preserve meaning).
    """
    sentences = SENTENCE_END.split(text)
    result: List[str] = []
    current = ""

    for sentence in sentences:
        candidate = (current + " " + sentence).strip()
        if len(candidate) <= max_length:
            current = candidate
        else:
            if current:
                result.append(current)
            current = sentence

    if current:
        result.append(current)

    return result


# ── Chunking strategies ────────────────────────────────────────────────────────
# chunk_by_para is the default but if the function is not able to clearly identify para then it falls back on chunk_by_overlap which uses window slide
def chunk_by_paragraphs(
    pages: List[Dict],
    min_length: int = 100,
    max_length: int = 1500,
) -> List[Dict]:
    """
    Split cleaned pages into chunks at paragraph boundaries (blank lines).

    Why paragraphs?
        Academic text organises ideas at paragraph level. Cutting within a
        paragraph loses the argument; merging paragraphs blurs distinct ideas.
        Preferred strategy for well-structured PDFs.

    Args:
        pages:      Output of clean_pages().
        min_length: Paragraphs shorter than this are discarded (captions,
                    isolated headings, stray lines).
        max_length: Paragraphs longer than this are split at sentence
                    boundaries so no chunk is unmanageably large.

    Returns:
        List of chunk dicts with keys:
            chunk_id, text, page, source, char_count
    """
    chunks: List[Dict] = []
    chunk_id = 0

    for page in pages:
        paragraphs = page["text"].split("\n\n")

        for para in paragraphs:
            para = para.strip()
            if len(para) < min_length:
                continue

            sub_chunks = (
                _split_at_sentences(para, max_length)
                if len(para) > max_length
                else [para]
            )

            for sub in sub_chunks:
                sub = sub.strip()
                if sub:
                    chunks.append({
                        "chunk_id":   chunk_id,
                        "text":       sub,
                        "page":       page["page"],
                        "source":     page["source"],
                        "char_count": len(sub),
                    })
                    chunk_id += 1

    return chunks


def chunk_with_overlap(
    pages: List[Dict],
    chunk_size: int = 512,
    overlap: int = 64,
) -> List[Dict]:
    """
    Fixed-size sliding-window chunking with overlap.

    Why overlap?
        A sentence that straddles a chunk boundary is fully present in at
        least one chunk, so no context is silently lost.

    When to use instead of chunk_by_paragraphs?
        - Scanned / OCR'd PDFs where paragraph breaks are unreliable.
        - Very dense text with few blank lines.
        - When downstream embedding model expects fixed-length input.

    Args:
        pages:      Output of clean_pages().
        chunk_size: Maximum characters per chunk.
        overlap:    Characters shared between consecutive chunks.

    Returns:
        List of chunk dicts with keys:
            chunk_id, text, source, char_start, char_end, char_count
    """
    if not pages:
        return []

    full_text = "\n\n".join(p["text"] for p in pages)
    source = pages[0]["source"]

    chunks: List[Dict] = []
    chunk_id = 0
    start = 0

    while start < len(full_text):
        end = min(start + chunk_size, len(full_text))
        chunk_text = full_text[start:end].strip()

        if chunk_text:
            chunks.append({
                "chunk_id":   chunk_id,
                "text":       chunk_text,
                "source":     source,
                "page":       0,        
                "char_start": start,
                "char_end":   end,
                "char_count": len(chunk_text),
            })
            chunk_id += 1

        start += chunk_size - overlap

    return chunks```

# File: src/ingestion/dry_run.py
```python
# dry_run.py
import sys
from pathlib import Path

from src.ingestion.pdf_extractor import extract_pdf
from src.ingestion.text_cleaner  import clean_pages
from src.ingestion.chunker       import chunk_by_paragraphs


def separator(title):
    print(f"\n{'='*55}\n  {title}\n{'='*55}")

def ok(msg):   print(f"  ✓  {msg}")
def fail(msg): print(f"  ✗  {msg}")
def info(msg): print(f"     {msg}")

def collect_pdfs(args) -> list:
    pdfs = []
    for arg in args:
        p = Path(arg)
        if p.is_dir():
            found = sorted(p.glob("*.pdf"))
            if not found:
                print(f"  ⚠  No PDFs found in folder: {p}")
            pdfs.extend(found)
        elif p.suffix.lower() == ".pdf":
            if p.exists():
                pdfs.append(p)
            else:
                print(f"  ⚠  File not found, skipping: {p}")
        else:
            print(f"  ⚠  Not a PDF, skipping: {p}")
    return pdfs


def run_single(pdf_path: Path) -> dict:
    result = {
        "file":    pdf_path.name,
        "passed":  False,
        "layout":  "unknown",
        "pages":   0,
        "cleaned": 0,
        "chunks":  0,
        "error":   None,
    }

    try:
        # Stage 1 — Extract (layout handled automatically by pymupdf4llm)
        pages, layout = extract_pdf(str(pdf_path))
        result["layout"] = layout
        info(f"Layout detected : {layout.upper()}")

        if not pages:
            result["error"] = "No pages extracted"
            return result
        result["pages"] = len(pages)
        ok(f"Extracted  : {len(pages)} pages")

        # Stage 2 — Clean
        cleaned = clean_pages(pages)
        if not cleaned:
            result["error"] = "All pages empty after cleaning"
            return result
        result["cleaned"] = len(cleaned)

        chars_before = sum(len(p["text"]) for p in pages)
        chars_after  = sum(len(p["text"]) for p in cleaned)
        reduction    = 100 * (1 - chars_after / chars_before) if chars_before else 0
        ok(f"Cleaned    : {len(cleaned)} pages  ({reduction:.1f}% noise removed)")

        # Stage 3 — Chunk
        chunks = chunk_by_paragraphs(cleaned, min_length=100, max_length=1500)
        if not chunks:
            result["error"] = "No chunks produced — try lowering min_length"
            return result
        result["chunks"] = len(chunks)

        lengths = [c["char_count"] for c in chunks]
        ok(f"Chunks     : {len(chunks)}  |  avg {sum(lengths)//len(lengths)} chars  "
           f"|  min {min(lengths)}  |  max {max(lengths)}")

        # Stage 4 — Structure check
        required_keys = {"chunk_id", "text", "page", "source", "char_count"}
        for chunk in chunks:
            missing = required_keys - set(chunk.keys())
            if missing:
                result["error"] = f"Chunk missing keys: {missing}"
                return result

        too_long = [c for c in chunks if c["char_count"] > 1500]
        if too_long:
            fail(f"{len(too_long)} chunks exceed max_length=1500")
        else:
            ok(f"All chunks within size limits")

        info(f"\n  First chunk preview:")
        info(f"  {'-'*45}")
        info(f"  {chunks[0]['text'][:300].replace(chr(10), ' ')}")
        info(f"  {'-'*45}")

        result["passed"] = True

    except Exception as e:
        result["error"] = str(e)

    return result


def main():
    if len(sys.argv) < 2:
        print("\nUsage:")
        print("  python dry_run.py paper1.pdf")
        print("  python dry_run.py paper1.pdf paper2.pdf")
        print("  python dry_run.py papers/\n")
        sys.exit(1)

    pdfs = collect_pdfs(sys.argv[1:])
    if not pdfs:
        print("\n✗  No valid PDF files found.\n")
        sys.exit(1)

    print(f"\n  Found {len(pdfs)} PDF(s) to process.")
    results = []

    for i, pdf_path in enumerate(pdfs, start=1):
        separator(f"PDF {i}/{len(pdfs)}  —  {pdf_path.name}")
        result = run_single(pdf_path)
        results.append(result)
        if not result["passed"]:
            fail(f"FAILED  →  {result['error']}")

    # Summary table
    separator("SUMMARY")
    passed = [r for r in results if r["passed"]]
    failed = [r for r in results if not r["passed"]]

    col = 28
    print(f"\n  {'File':<{col}} {'Layout':<14} {'Pages':>5}  {'Chunks':>6}  {'Status'}")
    print(f"  {'-'*col}  {'-'*14}  {'-----':>5}  {'------':>6}  {'------'}")
    for r in results:
        status = "✓ passed" if r["passed"] else f"✗ {r['error']}"
        print(f"  {r['file']:<{col}} {r['layout']:<14}  {r['pages']:>5}  {r['chunks']:>6}  {status}")

    print(f"\n  {len(passed)}/{len(results)} PDFs passed.")
    if failed:
        for r in failed:
            print(f"    ✗  {r['file']}  →  {r['error']}")
    print()


if __name__ == "__main__":
    main()```

# File: src/ingestion/embedder.py
```python
# src/ingestion/embedder.py

from pathlib import Path
from typing import List
import chromadb
from sentence_transformers import SentenceTransformer

CHROMA_PATH = "chroma_db"

# This model downloads once (~90MB), then runs fully offline
# all-MiniLM-L6-v2 is the sweet spot: fast, small, good quality
MODEL = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")

def get_chroma_client():
    return chromadb.PersistentClient(path=CHROMA_PATH)

def get_or_create_collection(client, collection_name: str = "research_papers"):
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )

def embed_and_store(chunks: List[dict], collection_name: str = "research_papers"):
    """
    Embeds chunks locally using sentence-transformers
    and stores them in ChromaDB.
    """
    client = get_chroma_client()
    collection = get_or_create_collection(client, collection_name)

    texts = [c["text"] for c in chunks]
    ids = [str(c["chunk_id"]) for c in chunks]
    metadatas = [
        {
            "source": c.get("source", "unknown"),
            "page":   str(c.get("page", 0)),
            "chunk_id": str(c["chunk_id"])
        }
        for c in chunks
    ]

    print(f"[embedder] Embedding {len(texts)} chunks locally...")
    embeddings = MODEL.encode(texts, show_progress_bar=True).tolist()

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print(f"[embedder] Stored {len(texts)} chunks in ChromaDB at '{CHROMA_PATH}'")
    return collection

def retrieve_by_source(
    source: str,
    query: str = "methodology findings results limitations",
    collection_name: str = "research_papers",
    n_results: int = 30
) -> List[dict]:
    """
    Retrieves chunks filtered to a specific source PDF.
    Uses ChromaDB's where clause to filter by metadata before semantic search.

    Args:
        source:    The filename e.g. 'retrieval_augmented_generation.pdf'
        query:     Semantic query to rank the filtered chunks
        n_results: Max chunks to return
    """
    client     = get_chroma_client()
    collection = get_or_create_collection(client, collection_name)

    query_embedding = MODEL.encode([query]).tolist()[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        where={"source": source},          # ← this is the key fix
        include=["documents", "metadatas", "distances"]
    )

    # ChromaDB returns empty lists if no results, not an error
    if not results["documents"] or not results["documents"][0]:
        print(f"[embedder] No chunks found for source='{source}'")
        return []

    retrieved = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        retrieved.append({
            "text":             doc,
            "source":           meta.get("source"),
            "page":             meta.get("page"),
            "similarity_score": round(1 - dist, 4)
        })

    return retrieved


def list_sources(collection_name: str = "research_papers") -> List[str]:
    """
    Returns all unique source filenames currently stored in ChromaDB.
    Useful for the summariser to know which papers are available.
    """
    client     = get_chroma_client()
    collection = get_or_create_collection(client, collection_name)

    # Get all metadata (no query needed)
    results = collection.get(include=["metadatas"])
    sources = list({m["source"] for m in results["metadatas"] if m.get("source")})
    return sorted(sources)

def retrieve(query: str, collection_name: str = "research_papers", n_results: int = 5) -> List[dict]:
    """
    Embeds a query locally and retrieves the top-n most similar chunks.
    """
    client = get_chroma_client()
    collection = get_or_create_collection(client, collection_name)

    query_embedding = MODEL.encode([query]).tolist()[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        include=["documents", "metadatas", "distances"]
    )

    retrieved = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        retrieved.append({
            "text":             doc,
            "source":           meta.get("source"),
            "page":             meta.get("page"),
            "similarity_score": round(1 - dist, 4)
        })

    return retrieved

def reset_collection(collection_name: str = "research_papers"):
    """Deletes and recreates the collection. Use in tests to ensure clean state."""
    client = get_chroma_client()
    try:
        client.delete_collection(collection_name)
        print(f"[embedder] Deleted collection '{collection_name}'")
    except Exception:
        pass  # collection didn't exist yet, that's fine
    return get_or_create_collection(client, collection_name)```

# File: src/ingestion/pdf_extractor.py
```python
# src/ingestion/pdf_extractor.py
from pathlib import Path
from typing import List, Dict, Tuple
import fitz  # pymupdf
import pymupdf4llm


def detect_columns(pdf_path: str, sample_pages: int = 3) -> str:
    
    try:
        doc        = fitz.open(pdf_path)
        total      = len(doc)
        # Skip first page (usually title/abstract - single column even in 2-col papers)
        start      = min(1, total - 1)
        end        = min(start + sample_pages, total)

        multi_votes  = 0
        single_votes = 0

        for page_idx in range(start, end):
            page       = doc[page_idx]
            page_width = page.rect.width
            mid        = page_width / 2

            blocks = page.get_text("blocks")

            text_blocks = [b for b in blocks if b[6] == 0 and b[4].strip()]

            if len(text_blocks) < 3:
                single_votes += 1
                continue

            # Get left edge (x0) of each block
            x0_values = [b[0] for b in text_blocks]

            left_blocks  = [x for x in x0_values if x < mid * 0.8]
            right_blocks = [x for x in x0_values if x > mid * 0.4]

            right_starts_past_centre = [x for x in x0_values if x > mid * 0.6]

            is_multi = (
                len(left_blocks)              >= 2 and
                len(right_starts_past_centre) >= 2 and
                # Right column blocks must start well into right half
                any(x > mid * 0.7 for x in x0_values)
            )

            if is_multi:
                multi_votes += 1
            else:
                single_votes += 1

        doc.close()
        return "multi-column" if multi_votes > single_votes else "single-column"

    except Exception:
        return "single-column"


def extract_text_from_pdf(pdf_path: str) -> List[Dict]:
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages = []
    doc   = fitz.open(str(path))

    for page_num, page in enumerate(doc, start=1):
        raw_text = page.get_text("text")
        pages.append({
            "page":   page_num,
            "text":   raw_text,
            "source": path.name,
        })

    doc.close()
    return pages


def extract_text_by_blocks(pdf_path: str) -> List[Dict]:
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    page_chunks = pymupdf4llm.to_markdown(
        str(path),
        page_chunks=True,
        show_progress=False,
    )

    pages = []
    for chunk in page_chunks:
        pages.append({
            "page":   chunk.get("metadata", {}).get("page", 0) + 1,
            "text":   chunk.get("text", ""),
            "source": path.name,
        })
    return pages


def extract_pdf(pdf_path: str) -> Tuple[List[Dict], str]:
    layout = detect_columns(pdf_path)

    if layout == "multi-column":
        pages = extract_text_by_blocks(pdf_path)
    else:
        pages = extract_text_from_pdf(pdf_path)

    return pages, layout```

# File: src/ingestion/test_embedder.py
```python
# src/ingestion/test_embedder.py

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ingestion.embedder import embed_and_store, retrieve, reset_collection

dummy_chunks = [
    {"chunk_id": 0, "text": "Transformer models use self-attention mechanisms to process sequences.", "source": "paper1.pdf", "page": 1},
    {"chunk_id": 1, "text": "BERT is a bidirectional transformer pretrained on masked language modelling.", "source": "paper1.pdf", "page": 2},
    {"chunk_id": 2, "text": "GPT uses unidirectional attention and is trained autoregressively.", "source": "paper2.pdf", "page": 1},
    {"chunk_id": 3, "text": "Few-shot learning allows models to generalise from very few examples.", "source": "paper2.pdf", "page": 3},
    {"chunk_id": 4, "text": "Limitations of current LLMs include hallucination and lack of grounding.", "source": "paper3.pdf", "page": 5},
]

def test_embed_and_retrieve():
    # ✅ always start clean
    reset_collection()

    embed_and_store(dummy_chunks)

    query = "What are the limitations of large language models?"
    results = retrieve(query, n_results=3)

    print(f"\nQuery: '{query}'")
    print(f"Top {len(results)} results:\n")
    for i, r in enumerate(results):
        print(f"  [{i+1}] score={r['similarity_score']} | source={r['source']} p{r['page']}")
        print(f"       {r['text'][:120]}")
        print()

    assert len(results) == 3
    assert results[0]["similarity_score"] > 0.37

    # Check the right chunk won
    top_text = results[0]["text"].lower()
    assert "limitation" in top_text or "hallucination" in top_text, \
        f"Wrong chunk ranked first: {results[0]['text'][:80]}"

    print("✅ test passed")

if __name__ == "__main__":
    test_embed_and_retrieve()```

# File: src/ingestion/text_cleaner.py
```python
# ingestion/text_cleaner.py
import re
from typing import List, Dict


# ── Compiled regex patterns ────────────────────────────────────────────────────

# "meth-\nodology" → "methodology"  (hyphenated line breaks)
HYPHEN_LINEBREAK = re.compile(r"(\w+)-\n(\w+)")

# Two or more spaces/tabs → single space
MULTI_SPACE = re.compile(r"[ \t]{2,}")

# Standalone page numbers on their own line (e.g. "  42  ")
PAGE_NUMBER_LINE = re.compile(r"^\s*\d{1,4}\s*$", re.MULTILINE)

# Common journal header/footer lines (DOI, ISSN, copyright, download notices)
HEADER_FOOTER = re.compile(
    r"^.{0,120}(doi:|www\.|©|\bISSN\b|All rights reserved|Downloaded from|"
    r"Published by|Received:|Accepted:|Correspondence:).*$",
    re.IGNORECASE | re.MULTILINE,
)

# Three or more consecutive newlines → paragraph break (2 newlines)
EXCESS_NEWLINES = re.compile(r"\n{3,}")


# ── Unicode / ligature fix map ─────────────────────────────────────────────────
# PDF extraction often preserves typographic ligatures and smart quotes
# as raw Unicode code points; map them back to ASCII equivalents.

LIGATURE_MAP = {
    "\ufb01": "fi",   # ﬁ
    "\ufb02": "fl",   # ﬂ
    "\ufb00": "ff",   # ﬀ
    "\ufb03": "ffi",  # ﬃ
    "\ufb04": "ffl",  # ﬄ
    "\u2019": "'",    # right single quotation mark
    "\u2018": "'",    # left single quotation mark
    "\u201c": '"',    # left double quotation mark
    "\u201d": '"',    # right double quotation mark
    "\u2013": "-",    # en dash
    "\u2014": "--",   # em dash
    "\u00ad": "",     # soft hyphen (invisible; safe to remove)
    "\u200b": "",     # zero-width space
}


# ── Individual cleaning functions ──────────────────────────────────────────────

def fix_ligatures(text: str) -> str:
    """Replace Unicode ligatures and typographic punctuation with ASCII."""
    for char, replacement in LIGATURE_MAP.items():
        text = text.replace(char, replacement)
    return text


def remove_headers_footers(text: str) -> str:
    """Strip standalone page numbers and common journal header/footer lines."""
    text = PAGE_NUMBER_LINE.sub("", text)
    text = HEADER_FOOTER.sub("", text)
    return text


def fix_hyphenation(text: str) -> str:
    """Rejoin words that were hyphenated across a line break."""
    return HYPHEN_LINEBREAK.sub(r"\1\2", text)


def normalize_whitespace(text: str) -> str:
    """Collapse runs of spaces/tabs; reduce 3+ newlines to a paragraph break."""
    text = MULTI_SPACE.sub(" ", text)
    text = EXCESS_NEWLINES.sub("\n\n", text)
    return text.strip()


# ── Master cleaning pipeline ───────────────────────────────────────────────────

def clean_text(raw_text: str) -> str:
    """
    Run all cleaning steps in order:
      1. fix_ligatures        — must be first, regex patterns assume ASCII
      2. remove_headers_footers
      3. fix_hyphenation
      4. normalize_whitespace — must be last, earlier steps introduce spaces
    """
    text = fix_ligatures(raw_text)
    text = remove_headers_footers(text)
    text = fix_hyphenation(text)
    text = normalize_whitespace(text)
    return text


def clean_pages(pages: List[Dict]) -> List[Dict]:
    """
    Apply clean_text() to every page dict produced by the extractor.
    Empty pages (nothing left after cleaning) are dropped.

    Args:
        pages: output of extract_text_from_pdf() or extract_text_by_blocks()

    Returns:
        Cleaned list of page dicts with the same structure.
    """
    cleaned = []
    for page in pages:
        cleaned_text = clean_text(page["text"])
        if cleaned_text:                          # drop blank pages
            cleaned.append({**page, "text": cleaned_text})
    return cleaned```

