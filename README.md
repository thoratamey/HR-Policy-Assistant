# Employee Policy Assistant

A Streamlit app that lets employees ask questions about a company HR policy PDF and get **grounded answers with page citations**. It uses Retrieval-Augmented Generation (RAG) with Google Gemini embeddings, a FAISS vector index, and strict guardrails so the assistant refuses to answer when the document doesn't contain the information.

## Demo Video
https://github.com/user-attachments/assets/0381a486-3c42-4657-9c7b-d2bc8a504d57

<img width="1355" height="602" alt="image" src="https://github.com/user-attachments/assets/569b3946-6957-468b-b667-f915e94aa609" />


## Features

- **PDF upload**: upload any text-based HR policy handbook from the sidebar.
- **HR document validation**: a keyword heuristic, with a Gemini classifier fallback, rejects non-HR files (recipes, invoices, itineraries, code, etc.).
- **Semantic search**: the PDF is split into overlapping chunks, embedded with Gemini, and indexed in FAISS (cosine similarity via L2-normalized inner product).
- **Grounded answers**: Gemini answers using only the retrieved context and cites page numbers for each claim.
- **Hallucination guardrails**: a similarity threshold plus a strict system prompt. If nothing relevant is found, the app returns a fixed refusal message.
- **Source transparency**: every answer has an expandable "View Policy Sources" panel showing the matched text, page number, and match score.
- **Model fallback and retry**: automatic retry on 429/500/503 errors, and fallback across multiple embedding and generation models.
- **Interactive UI**:
  - Topic Explorer (leave, work hours, pay and benefits, notice period)
  - Quick-start sample questions
  - Page chunk inspector
  - Adjustable retrieval settings (top-k, relevance threshold)
  - Clear Chat / Reset buttons
  - Custom "Warm Sand" theme

## How It Works

```
PDF ──► extract text per page (PyMuPDF)
    ──► chunk (1000 chars, 200 overlap) with page metadata
    ──► validate it is an HR policy document
    ──► embed chunks (Gemini) ──► FAISS IndexFlatIP

Question ──► embed query ──► top-k similarity search
         ──► filter by relevance threshold
         ──► Gemini answers from context only, with page citations
         ──► answer + expandable source snippets
```

1. **Extraction and chunking**: text is read page by page and split into overlapping chunks so clauses that straddle a boundary are still retrievable.
2. **Validation**: the first chunks are scored against HR and non-HR keyword sets. Ambiguous documents are classified by a Gemini model that returns JSON (`is_hr_policy`, `reason`).
3. **Indexing**: embeddings are normalized and stored in a `faiss.IndexFlatIP`, so inner product equals cosine similarity. The index is cached per uploaded file with `st.cache_resource`.
4. **Retrieval**: the query is embedded and the top-k chunks are returned with scores.
5. **Generation**: chunks scoring below the threshold are dropped. The rest are passed to Gemini with a system prompt that forbids outside knowledge and requires page citations.

## Tech Stack

| Component | Library |
|---|---|
| UI | [Streamlit](https://streamlit.io/) |
| PDF parsing | [PyMuPDF](https://pymupdf.readthedocs.io/) (`fitz`) |
| Vector search | [FAISS](https://github.com/facebookresearch/faiss) |
| Embeddings and LLM | [Google Gen AI SDK](https://github.com/googleapis/python-genai) (`google-genai`) |
| Numerics | NumPy |
| Config | python-dotenv |

## Getting Started

### Prerequisites

- Python 3.10 or newer (the code uses `list[dict]` and `X | None` type syntax)
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey)

### Installation

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd <your-repo-folder>

# 2. (Recommended) Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install streamlit pymupdf faiss-cpu numpy python-dotenv google-genai
```

Or put the following in a `requirements.txt` and run `pip install -r requirements.txt`:

```
streamlit
pymupdf
faiss-cpu
numpy
python-dotenv
google-genai
```

### Configuration

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_api_key_here
```

`GOOGLE_API_KEY` is also accepted. You can alternatively set the key as a system environment variable.

> Never commit your `.env` file. Add it to `.gitignore`.

### Run the App

```bash
streamlit run app.py
```

Replace `app.py` with the name of your main script. The app opens at `http://localhost:8501`.

## Usage

1. Upload an HR policy PDF using the sidebar.
2. Wait for the app to validate the document and build the index.
3. Ask a question in the chat box, click a sample question, or pick a topic in the Topic Explorer.
4. Read the answer and open **View Policy Sources** to verify the cited clauses.

**Example questions**

- How many sick leaves can an employee take annually?
- What is the carry forward rule for earned leave?
- What is the monthly home internet stipend?
- Does the company offer pet insurance? (returns the refusal message if not in the document)

## Settings

| Setting | Location | Default | Description |
|---|---|---|---|
| Top chunks retrieved | Sidebar → Retrieval Settings | 4 | Number of chunks fetched from FAISS (2–8). |
| Relevance threshold | Sidebar → Retrieval Settings | 0.25 | Minimum cosine similarity (0.0–0.8). Higher is stricter. |

Constants at the top of the script control the rest:

| Constant | Purpose |
|---|---|
| `EMBEDDING_MODELS` | Embedding models, tried in order. |
| `GENERATION_MODELS` | Generation models, tried in order on failure. |
| `REFUSAL_MESSAGE` | Response when the answer is not in the document. |
| `SAMPLE_QUESTIONS` / `TOPIC_PROMPTS` | Quick-start questions and Topic Explorer prompts. |
| `HR_KEYWORDS` / `NON_HR_SIGNALS` | Keyword sets for the document validation heuristic. |
| `WARM_SAND_THEME` | Color palette for the UI. |

Chunk size (`1000`) and overlap (`200`) are defaults in `extract_and_chunk_pdf()`.

## Project Structure

```
.
├── app.py          # Streamlit application (rename as needed)
├── .env            # API key (not committed)
└── README.md
```

## Limitations

- **Text-based PDFs only**: scanned or image-only PDFs have no extractable text and are rejected. OCR is not included.
- **One document at a time**: uploading a new file resets the chat.
- **Character-based chunking**: chunks may split mid-sentence, and clauses spanning pages are not merged.
- **In-memory index**: the FAISS index is rebuilt (and re-embedded) when the app restarts.
- **API dependent**: requires network access and is subject to Gemini API quotas and rate limits.

## Troubleshooting

| Problem | Fix |
|---|---|
| `GEMINI_API_KEY not found` | Add the key to `.env` or your environment and restart the app. |
| "Quota exceeded" or "temporarily unavailable" | Wait and retry, or check your Gemini API quota. |
| "No readable text found" | The PDF is probably scanned. Use a text-based PDF or run OCR first. |
| "Not an HR Policy Document" | The validator did not detect policy content. Upload a handbook covering leave, attendance, benefits, etc. |
| Model not found error | Update `GENERATION_MODELS` / `EMBEDDING_MODELS` to model names available to your API key. |
| Answers are always refused | Lower the relevance threshold or increase top-k in Retrieval Settings. |
