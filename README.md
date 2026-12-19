# Research Gap Agent

An AI-powered research assistant that analyses multiple academic papers and identifies **research gaps, recurring limitations, contradictions, and potential future research directions**.

Instead of reading papers one by one and manually comparing them, the agent creates structured paper summaries, performs cross-paper analysis, and ranks the most important research gaps.

## Demo

https://github.com/user-attachments/assets/e94232c9-2fa1-4f64-9cd0-5ea816fed534

## What It Does

Upload multiple research papers in PDF format and the agent:

1. **Extracts & cleans** text from the PDFs
2. **Chunks & embeds** the content into ChromaDB
3. **Summarises each paper** into methodology, findings, claims, and limitations
4. **Compares papers** to identify:

   * Agreements
   * Contradictions
   * Repeated limitations
5. **Identifies research gaps** across:

   * Methodology
   * Data
   * Theory
6. **Ranks gaps** using severity and frequency across papers
7. **Generates a structured research report**
8. Allows the report to be downloaded as **Markdown or Word**

The pipeline is orchestrated using LangGraph with error handling between major stages.

## Architecture

```text
                 ┌─────────────────┐
                 │   Upload PDFs   │
                 └────────┬────────┘
                          ↓
                ┌───────────────────┐
                │ PDF Extraction &  │
                │     Cleaning      │
                └────────┬──────────┘
                         ↓
                ┌───────────────────┐
                │ Chunking +        │
                │ Embeddings        │
                └────────┬──────────┘
                         ↓
                ┌───────────────────┐
                │ Paper Summariser  │
                └────────┬──────────┘
                         ↓
                ┌───────────────────┐
                │ Cross-Paper       │
                │ Analysis          │
                └────────┬──────────┘
                         ↓
                ┌───────────────────┐
                │ Research Gap      │
                │ Detection         │
                └────────┬──────────┘
                         ↓
                ┌───────────────────┐
                │ Gap Ranking +     │
                │ Report Generation │
                └───────────────────┘
```

## Tech Stack

* **Python**
* **LangGraph**: workflow orchestration
* **LangChain / Groq**: LLM-based analysis
* **ChromaDB**: vector storage and semantic retrieval
* **Sentence Transformers**: local embeddings
* **PyMuPDF / PyMuPDF4LLM**: PDF extraction
* **Streamlit**: web interface
* **python-docx**: Word report generation

The embedding layer uses `sentence-transformers/all-mpnet-base-v2` and persists vectors locally in ChromaDB.

## Key Features

### Paper Summarisation

Each paper is converted into a structured representation containing:

* Methodology
* Findings
* Claims
* Limitations

The summariser uses a map-reduce approach: individual chunks are summarised first and then consolidated into a paper-level summary.

### Cross-Paper Analysis

The agent compares multiple papers and identifies:

* Contradictory claims
* Shared findings
* Repeated limitations
* Overall synthesis

At least two papers are required for cross-paper analysis.

### Research Gap Detection

Gaps are classified as:

* **Methodology**: research design or evaluation weaknesses
* **Data**: dataset, domain, language, or realism limitations
* **Theory**: untested concepts or theoretical limitations

Each gap also receives:

* Severity
* Evidence
* Affected papers
* Suggested future work
* Frequency score
* Priority score

Gaps are then ranked by priority.

### RAG Question Answering

The repo also includes a RAG component (`src/feature/rag`) that retrieves relevant paper chunks from ChromaDB and generates answers with source-paper and page references. It is not connected to the Streamlit app yet.

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Soheb-Khann/research-gap-agent.git
cd research-gap-agent
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows**

```bash
venv\Scripts\activate
```

**macOS / Linux**

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your Groq API key

Create a `.env` file:

```env
GROQ_API_KEY=your_api_key_here
```

### 5. Run the application

```bash
streamlit run app.py
```

Then upload **two or more research papers** and click **Run Pipeline**.

## Output

The generated report contains:

* Papers analysed
* Analysis summary
* Cross-paper agreements
* Contradictions and tensions
* Repeated limitations
* Research gaps
* Severity and priority scores
* Evidence
* Suggested future work

Reports can be downloaded as **`.md`** or **`.docx`** files directly from the Streamlit interface.

## Limitations

* LLM-generated findings should be **verified by a domain expert**.
* Cross-paper analysis requires at least two papers.
* Results depend on the quality and structure of the uploaded PDFs.
* The current implementation uses a local ChromaDB store and resets the collection when starting a new analysis session.

---

**Built as an AI-assisted literature analysis tool to make the process of finding research gaps faster, more structured, and easier to explore.**

