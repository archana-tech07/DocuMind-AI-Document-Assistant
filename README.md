# DocuMind — Chat with PDF using RAG

A polished AI document research workspace. Upload a text-based PDF, ask questions in natural language, and get answers grounded in retrieved passages with page references.

## Features
- PDF upload and validation (20 MB limit)
- Page-aware text extraction with PyPDF
- Overlapping text chunking
- Semantic embeddings with Sentence Transformers (`all-MiniLM-L6-v2`)
- Similarity retrieval with NumPy
- Groq LLM integration for document-grounded answers
- Page references, responsive custom UI, and clear-session option

## Setup (Windows)
1. Open this folder in Antigravity or VS Code.
2. Create a virtual environment: `python -m venv .venv`
3. Activate it: `.venv\\Scripts\\activate`
4. Install: `pip install -r requirements.txt`
5. Copy `.env.example` to `.env` and add your own Groq API key.
6. Run: `python app.py`
7. Open `http://127.0.0.1:5000`

The first run downloads the embedding model and needs internet access. Never upload `.env` or API keys to GitHub.

## How RAG works
PDF text is extracted page by page, split into overlapping chunks, and converted into vectors. A question is embedded and compared with those vectors. The most relevant passages are sent to the LLM, which generates an answer based on the retrieved context.

## Limitations
Scanned/image-only PDFs are not supported in this starter version. Uploaded files and vectors are kept in memory for the active server session; restarting the server clears the index. Avoid uploading confidential documents and verify important answers against the PDF.

## Structure
- `app.py` — Flask routes, PDF processing, retrieval and LLM calls
- `templates/index.html` — user interface
- `static/style.css` — visual design
- `static/script.js` — upload and chat interactions
- `.env.example` — environment variable template
