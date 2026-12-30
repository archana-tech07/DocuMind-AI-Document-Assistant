
import os
import uuid
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, session
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from groq import Groq
from werkzeug.utils import secure_filename

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "local-dev-secret-change-me")
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

UPLOADS = Path("uploads")
UPLOADS.mkdir(exist_ok=True)

client = Groq(api_key=os.getenv("GROQ_API_KEY")) if os.getenv("GROQ_API_KEY") else None

store = {}


def chunks_for(text, size=850, overlap=140):
    words = text.split()
    out = []
    start = 0

    while start < len(words):
        end = min(start + size, len(words))
        part = " ".join(words[start:end]).strip()

        if part:
            out.append(part)

        if end == len(words):
            break

        start = max(end - overlap, start + 1)

    return out


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/upload", methods=["POST"])
def upload():
    f = request.files.get("file")

    if not f or not f.filename:
        return jsonify(error="Choose a PDF file first."), 400

    if not f.filename.lower().endswith(".pdf"):
        return jsonify(error="Only PDF files are supported."), 400

    did = str(uuid.uuid4())
    name = secure_filename(f.filename)
    path = UPLOADS / f"{did}_{name}"

    f.save(path)

    try:
        reader = PdfReader(str(path))
        texts = []

        for pn, page in enumerate(reader.pages, 1):
            t = (page.extract_text() or "").strip()

            if t:
                for part in chunks_for(t):
                    texts.append((pn, part))

        if not texts:
            path.unlink(missing_ok=True)
            return jsonify(
                error="No selectable text found. This may be a scanned PDF; OCR is not included yet."
            ), 422

        parts = [x[1] for x in texts]

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        vectors = vectorizer.fit_transform(parts)

        store[did] = {
            "name": name,
            "parts": parts,
            "pages": [x[0] for x in texts],
            "vectorizer": vectorizer,
            "vectors": vectors,
            "path": str(path)
        }

        session["doc"] = did

        return jsonify(
            filename=name,
            pages=len(reader.pages),
            chunks=len(parts),
            message="Document indexed and ready."
        )

    except Exception as e:
        path.unlink(missing_ok=True)
        app.logger.exception("PDF processing failed")
        return jsonify(error=f"Could not process PDF: {e}"), 500


@app.route("/api/chat", methods=["POST"])
def chat():
    if not client:
        return jsonify(
            error="Add your GROQ_API_KEY to the .env file, then restart the app."
        ), 503

    did = session.get("doc")
    doc = store.get(did)

    q = (request.get_json(silent=True) or {}).get("question", "").strip()

    if not q:
        return jsonify(error="Type a question."), 400

    if not doc:
        return jsonify(error="Upload a PDF first."), 400

    try:
        query_vector = doc["vectorizer"].transform([q])

        scores = cosine_similarity(
            query_vector,
            doc["vectors"]
        )[0]

        ids = np.argsort(scores)[::-1][:4]

        passages = []
        sources = []

        for i in ids:
            if float(scores[i]) < 0.01:
                continue

            passages.append(
                f"[Page {doc['pages'][int(i)]}]\n{doc['parts'][int(i)]}"
            )

            sources.append({
                "page": doc["pages"][int(i)]
            })

        if not passages:
            return jsonify(
                answer="I couldn't find enough relevant information in this document.",
                sources=[]
            )

        prompt = (
            "Answer only from the document context. "
            "If the answer is not present, say the document does not provide "
            "enough information. Never invent facts. Be clear and concise."
        )

        result = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            temperature=0.2,
            messages=[
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": (
                        "DOCUMENT CONTEXT:\n"
                        + "\n\n".join(passages)
                        + "\n\nQUESTION:\n"
                        + q
                    )
                }
            ]
        )

        return jsonify(
            answer=result.choices[0].message.content,
            sources=sources
        )

    except Exception:
        app.logger.exception("Chat request failed")
        return jsonify(
            error="AI service failed. Check your API key and internet connection."
        ), 502


@app.route("/api/reset", methods=["POST"])
def reset():
    did = session.pop("doc", None)

    if did and did in store:
        d = store.pop(did)
        Path(d["path"]).unlink(missing_ok=True)

    return jsonify(success=True)


@app.errorhandler(413)
def too_big(_):
    return jsonify(error="PDF must be under 20 MB."), 413


if __name__ == "__main__":
    app.run(debug=True, port=5000)
