"""
Career Document Assistant — Streamlit + Groq + Hybrid RAG

Run:
    pip install -r requirements.txt
    streamlit run app.py

Set GROQ_API_KEY in Streamlit secrets or environment variables.
"""

from __future__ import annotations

import io
import os
import re
import hashlib
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import streamlit as st
import requests
from bs4 import BeautifulSoup
from groq import Groq
from pypdf import PdfReader
from docx import Document
from sentence_transformers import SentenceTransformer, CrossEncoder
import faiss
import numpy as np
from rank_bm25 import BM25Okapi


# ----------------------------- Configuration -----------------------------

st.set_page_config(
    page_title="Career Document Assistant",
    page_icon="🧭",
    layout="wide",
)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
CHUNK_SIZE = 900
CHUNK_OVERLAP = 160
TOP_K = 8

st.title("🧭 Career Document Assistant")
st.caption(
    "Build a searchable professional profile from your documents, then create "
    "job-specific, evidence-grounded career documents with Groq."
)


# ----------------------------- Data structures ----------------------------

@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: int


# ----------------------------- Text extraction ----------------------------

def extract_pdf(file_bytes: bytes, filename: str) -> list[dict[str, Any]]:
    """Extract PDF text page by page, retaining page metadata."""
    records = []
    reader = PdfReader(io.BytesIO(file_bytes))
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            records.append({
                "text": text,
                "source": filename,
                "page": page_number,
            })
    return records


def extract_docx(file_bytes: bytes, filename: str) -> list[dict[str, Any]]:
    """Extract paragraphs and tables from a DOCX file."""
    doc = Document(io.BytesIO(file_bytes))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    text = "\n".join(parts)
    return [{"text": text, "source": filename, "page": None}] if text.strip() else []


def extract_text_file(file_bytes: bytes, filename: str) -> list[dict[str, Any]]:
    text = file_bytes.decode("utf-8", errors="replace")
    return [{"text": text, "source": filename, "page": None}] if text.strip() else []


def extract_uploaded_file(uploaded_file) -> list[dict[str, Any]]:
    data = uploaded_file.getvalue()
    name = uploaded_file.name
    suffix = os.path.splitext(name)[1].lower()
    if suffix == ".pdf":
        return extract_pdf(data, name)
    if suffix == ".docx":
        return extract_docx(data, name)
    if suffix in {".txt", ".md"}:
        return extract_text_file(data, name)
    raise ValueError(f"Unsupported file type: {suffix}")


# ----------------------------- Job URL parsing ----------------------------

def extract_job_from_url(url: str) -> tuple[str, str]:
    """
    Fetch publicly accessible job pages.
    Many job boards block automated requests; in that case ask the user to paste
    the job description instead.
    """
    url = url.strip()
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Enter a complete URL beginning with https:// or http://")

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/122 Safari/537.36"
        )
    }
    response = requests.get(url, headers=headers, timeout=20)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    for element in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        element.decompose()

    title = soup.title.get_text(" ", strip=True) if soup.title else parsed.netloc
    main = soup.find("main") or soup.find("article") or soup.body or soup
    text = main.get_text("\n", strip=True)
    text = re.sub(r"\n{3,}", "\n\n", text)
    if len(text) < 250:
        raise ValueError(
            "The page did not expose enough readable job-description text. "
            "Paste the job requirements into the text box instead."
        )
    return title, text[:30000]


# ----------------------------- Chunking and RAG ----------------------------

def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_records(records: list[dict[str, Any]]) -> list[Chunk]:
    """Split source records into overlapping word chunks."""
    chunks: list[Chunk] = []
    for record in records:
        words = clean_text(record["text"]).split()
        start = 0
        local_id = 0
        while start < len(words):
            end = min(start + CHUNK_SIZE, len(words))
            piece = " ".join(words[start:end])
            page = record.get("page")
            source = record["source"] + (f" — page {page}" if page else "")
            if piece.strip():
                chunks.append(Chunk(piece, source, local_id))
            if end == len(words):
                break
            start = max(end - CHUNK_OVERLAP, start + 1)
            local_id += 1
    return chunks


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9+#.]+", text.lower())


@st.cache_resource(show_spinner="Loading local embedding and reranking models…")
def load_models():
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    reranker = CrossEncoder(RERANKER_MODEL)
    return embedder, reranker


class HybridRAG:
    """FAISS semantic retrieval + BM25 lexical retrieval + cross-encoder reranking."""

    def __init__(self, chunks: list[Chunk], embedder, reranker):
        if not chunks:
            raise ValueError("No readable text was found in the uploaded files.")
        self.chunks = chunks
        self.embedder = embedder
        self.reranker = reranker

        vectors = embedder.encode(
            [c.text for c in chunks],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")

        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[dict[str, Any]]:
        q_vector = self.embedder.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")

        semantic_count = min(max(top_k * 3, 12), len(self.chunks))
        scores, indices = self.index.search(q_vector, semantic_count)
        semantic_rank = {
            int(idx): rank for rank, idx in enumerate(indices[0]) if idx >= 0
        }

        lexical_scores = self.bm25.get_scores(tokenize(query))
        lexical_order = np.argsort(lexical_scores)[::-1][:semantic_count]
        lexical_rank = {int(idx): rank for rank, idx in enumerate(lexical_order)}

        # Reciprocal Rank Fusion combines lexical and semantic rankings.
        candidate_ids = set(semantic_rank) | set(lexical_rank)
        fused = []
        for idx in candidate_ids:
            score = (
                1 / (60 + semantic_rank[idx])
                if idx in semantic_rank else 0
            ) + (
                1 / (60 + lexical_rank[idx])
                if idx in lexical_rank else 0
            )
            fused.append((idx, score))

        candidates = sorted(fused, key=lambda item: item[1], reverse=True)[: max(top_k * 2, 12)]
        pairs = [(query, self.chunks[idx].text) for idx, _ in candidates]
        rerank_scores = self.reranker.predict(pairs) if pairs else []

        reranked = sorted(
            zip(candidates, rerank_scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )[:top_k]

        results = []
        for ((idx, fusion_score), rerank_score) in reranked:
            chunk = self.chunks[idx]
            results.append({
                "text": chunk.text,
                "source": chunk.source,
                "score": float(rerank_score),
            })
        return results


def build_rag(records: list[dict[str, Any]]) -> HybridRAG:
    chunks = chunk_records(records)
    embedder, reranker = load_models()
    return HybridRAG(chunks, embedder, reranker)


# ----------------------------- Groq generation ----------------------------

def get_groq_client() -> Groq:
    api_key = st.secrets.get("GROQ_API_KEY", os.getenv("GROQ_API_KEY", ""))
    if not api_key:
        st.error(
            "Groq API key not found. Add GROQ_API_KEY to .streamlit/secrets.toml "
            "or set it as an environment variable."
        )
        st.stop()
    return Groq(api_key=api_key)


def format_context(results: list[dict[str, Any]]) -> str:
    blocks = []
    for i, item in enumerate(results, start=1):
        blocks.append(
            f"[PROFILE SOURCE {i}: {item['source']}]\n{item['text']}"
        )
    return "\n\n".join(blocks)


def generate_document(
    client: Groq,
    model: str,
    document_type: str,
    job_text: str,
    context: str,
    extra_instructions: str,
    tone: str,
    length: str,
) -> str:
    system_prompt = """
You are an expert technical recruiter, career strategist, and professional
resume writer. Create accurate, role-specific career documents.

NON-NEGOTIABLE EVIDENCE RULES:
1. Treat the supplied profile excerpts as the only source of candidate facts.
2. Never invent employers, job titles, dates, degrees, certifications, tools,
   achievements, metrics, project scope, responsibilities, or outcomes.
3. Do not convert exposure or familiarity into expert-level proficiency.
4. If a job requirement is not supported by the profile, do not claim it.
   Where useful, identify it as a gap or transferable skill in a separate note.
5. You may reorganize, clarify, and strengthen wording without changing facts.
6. Keep metrics exactly as supported by the source. Do not manufacture numbers.
7. Avoid generic claims, keyword stuffing, and repetitive phrases.
8. Use relevant job-description keywords naturally.
9. Do not include source citations inside the final resume/letter unless asked.
10. If key information is missing, use a clear [PLACEHOLDER] rather than guessing.

Return the requested document only, followed by a short section titled
"Verification notes" listing any placeholders, unsupported job requirements,
or facts the candidate should confirm. Do not fabricate information to fill gaps.
"""
    user_prompt = f"""
DOCUMENT TO CREATE: {document_type}
TONE: {tone}
LENGTH: {length}

JOB DESCRIPTION / REQUIREMENTS:
{job_text}

RETRIEVED CANDIDATE PROFILE EVIDENCE:
{context}

ADDITIONAL USER INSTRUCTIONS:
{extra_instructions or "None"}

Create a tailored, ATS-readable document. Prioritize evidence-backed relevance
to the role. For a resume, use clear headings and concise achievement bullets.
For a cover letter, connect the candidate's strongest relevant evidence to the
employer's needs and avoid repeating the resume verbatim.
"""
    response = client.chat.completions.create(
        model=model,
        temperature=0.25,
        max_tokens=5000,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return response.choices[0].message.content or ""


# ----------------------------- Export helpers ------------------------------

def markdown_to_docx(markdown_text: str, title: str) -> bytes:
    """Create a clean DOCX export; Markdown markers are simplified."""
    doc = Document()
    doc.add_heading(title, level=0)

    for raw_line in markdown_text.splitlines():
        line = raw_line.rstrip()
        if not line:
            continue
        if line.startswith("### "):
            doc.add_heading(line[4:], level=3)
        elif line.startswith("## "):
            doc.add_heading(line[3:], level=2)
        elif line.startswith("# "):
            doc.add_heading(line[2:], level=1)
        elif line.startswith(("- ", "* ")):
            doc.add_paragraph(line[2:], style="List Bullet")
        elif re.match(r"^\d+\.\s", line):
            doc.add_paragraph(re.sub(r"^\d+\.\s", "", line), style="List Number")
        else:
            # Remove common inline Markdown emphasis for a readable DOCX.
            line = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
            line = re.sub(r"\*(.*?)\*", r"\1", line)
            doc.add_paragraph(line)

    output = io.BytesIO()
    doc.save(output)
    return output.getvalue()


# ----------------------------- Session state -------------------------------

if "profile_records" not in st.session_state:
    st.session_state.profile_records = []
if "rag" not in st.session_state:
    st.session_state.rag = None
if "generated_docs" not in st.session_state:
    st.session_state.generated_docs = {}


# ----------------------------- Sidebar -------------------------------------

with st.sidebar:
    st.header("⚙️ Settings")
    groq_model = st.text_input("Groq model ID", value=DEFAULT_GROQ_MODEL)
    tone = st.selectbox(
        "Writing tone",
        ["Professional and confident", "Concise and direct", "Technical and detailed"],
    )
    length = st.selectbox(
        "Document length",
        ["Standard", "Concise", "Detailed"],
        index=0,
    )
    st.divider()
    st.caption("RAG pipeline")
    st.write("1. PDF/DOCX/TXT/MD extraction")
    st.write("2. Overlapping text chunks")
    st.write("3. Sentence-transformer embeddings")
    st.write("4. FAISS + BM25 hybrid retrieval")
    st.write("5. Reciprocal Rank Fusion")
    st.write("6. Cross-encoder reranking")
    st.write("7. Groq grounded generation")


# ----------------------------- Profile builder ----------------------------

st.header("1. Build your professional profile")
st.write(
    "Upload your existing CV, project summaries, employment letters, certificates, "
    "portfolio documents, performance reviews, or other material that describes "
    "your experience. You can upload multiple files."
)

uploaded_files = st.file_uploader(
    "Upload profile documents",
    type=["pdf", "docx", "txt", "md"],
    accept_multiple_files=True,
    help="Scanned PDFs may need OCR before their text can be retrieved.",
)

col1, col2 = st.columns([1, 1])
with col1:
    build_clicked = st.button("Build / Refresh Profile", type="primary", use_container_width=True)
with col2:
    clear_clicked = st.button("Clear Profile", use_container_width=True)

if clear_clicked:
    st.session_state.profile_records = []
    st.session_state.rag = None
    st.session_state.generated_docs = {}
    st.success("Profile cleared.")
    st.rerun()

if build_clicked:
    if not uploaded_files:
        st.warning("Upload at least one profile document first.")
    else:
        extracted = []
        errors = []
        with st.spinner("Extracting and indexing your profile documents…"):
            for file in uploaded_files:
                try:
                    extracted.extend(extract_uploaded_file(file))
                except Exception as exc:
                    errors.append(f"{file.name}: {exc}")

            if extracted:
                try:
                    rag = build_rag(extracted)
                    st.session_state.profile_records = extracted
                    st.session_state.rag = rag
                    st.session_state.generated_docs = {}
                    st.success(
                        f"Profile indexed successfully: {len(uploaded_files)} uploaded "
                        f"file(s), {len(extracted)} extracted section(s), "
                        f"{len(rag.chunks)} searchable chunks."
                    )
                except Exception as exc:
                    st.error(f"Could not build the retrieval index: {exc}")
            else:
                st.error("No text could be extracted from the uploaded files.")
        for error in errors:
            st.warning(error)

if st.session_state.profile_records:
    with st.expander("View extracted profile text", expanded=False):
        for record in st.session_state.profile_records:
            label = record["source"]
            if record.get("page"):
                label += f" — page {record['page']}"
            st.markdown(f"**{label}**")
            st.text_area(
                "Extracted text",
                record["text"],
                height=130,
                key="preview_" + hashlib.md5(label.encode()).hexdigest(),
            )

st.divider()


# ----------------------------- Job requirements ---------------------------

st.header("2. Add job requirements")
job_input_mode = st.radio(
    "How would you like to provide the job description?",
    ["Paste text", "Provide a URL"],
    horizontal=True,
)

job_title = ""
job_text = ""

if job_input_mode == "Paste text":
    job_title = st.text_input("Job title (optional)", placeholder="e.g. Automation Project Manager")
    job_text = st.text_area(
        "Job description / requirements",
        height=260,
        placeholder="Paste the complete job description, responsibilities, and required qualifications here…",
    )
else:
    job_url = st.text_input("Job posting URL", placeholder="https://…")
    if st.button("Fetch job description"):
        if not job_url.strip():
            st.warning("Enter a job posting URL.")
        else:
            try:
                with st.spinner("Fetching and extracting the job page…"):
                    fetched_title, fetched_text = extract_job_from_url(job_url)
                st.session_state.fetched_job_title = fetched_title
                st.session_state.fetched_job_text = fetched_text
                st.success("Job page extracted. Review the text below before generating.")
            except Exception as exc:
                st.error(f"Could not fetch this job page: {exc}")

    job_title = st.text_input(
        "Job title / page title",
        value=st.session_state.get("fetched_job_title", ""),
    )
    job_text = st.text_area(
        "Extracted job description (editable)",
        value=st.session_state.get("fetched_job_text", ""),
        height=260,
        placeholder="Fetched job description will appear here. You can also paste it manually.",
    )

st.divider()


# ----------------------------- Document generation ------------------------

st.header("3. Generate career documents")
document_types = st.multiselect(
    "Select documents to generate",
    [
        "Tailored resume",
        "Cover letter",
        "Recruiter / hiring-manager email",
        "Professional summary",
        "Key skills and experience match",
        "Interview preparation brief",
    ],
    default=["Tailored resume", "Cover letter"],
)

extra_instructions = st.text_area(
    "Additional instructions (optional)",
    placeholder=(
        "For example: emphasize PLC/SCADA project delivery, keep the resume to "
        "two pages, use a UK-style CV, or address a career transition."
    ),
    height=100,
)

generate_clicked = st.button(
    "Generate selected documents",
    type="primary",
    use_container_width=True,
    disabled=not bool(st.session_state.rag),
)

if not st.session_state.rag:
    st.info("Build your professional profile first to enable document generation.")

if generate_clicked:
    if not job_text.strip():
        st.warning("Provide the job description as text or fetch it from a URL.")
    elif not document_types:
        st.warning("Select at least one document type.")
    else:
        client = get_groq_client()
        with st.spinner("Retrieving relevant profile evidence and generating documents…"):
            # A broad query plus role-specific terms improves retrieval coverage.
            retrieval_query = (
                f"{job_title}\n{job_text}\n"
                "Candidate employment history, education, certifications, technical "
                "skills, projects, responsibilities, achievements, measurable results."
            )
            retrieved = st.session_state.rag.retrieve(retrieval_query, top_k=TOP_K)
            context = format_context(retrieved)

            st.session_state.last_retrieved = retrieved
            for doc_type in document_types:
                try:
                    output = generate_document(
                        client=client,
                        model=groq_model.strip(),
                        document_type=doc_type,
                        job_text=job_text,
                        context=context,
                        extra_instructions=extra_instructions,
                        tone=tone,
                        length=length,
                    )
                    st.session_state.generated_docs[doc_type] = output
                except Exception as exc:
                    st.error(f"Generation failed for {doc_type}: {exc}")

        st.success("Generation complete. Review all facts before using the documents.")


# ----------------------------- Results ------------------------------------

if st.session_state.generated_docs:
    st.header("4. Review and download")
    for index, (doc_type, content) in enumerate(st.session_state.generated_docs.items()):
        with st.expander(doc_type, expanded=(index == 0)):
            st.markdown(content)
            safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", doc_type.lower()).strip("_")
            st.download_button(
                "Download as Markdown",
                data=content.encode("utf-8"),
                file_name=f"{safe_name}.md",
                mime="text/markdown",
                key=f"md_{safe_name}",
            )
            st.download_button(
                "Download as Word (.docx)",
                data=markdown_to_docx(content, doc_type),
                file_name=f"{safe_name}.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                key=f"docx_{safe_name}",
            )

if "last_retrieved" in st.session_state:
    with st.expander("Inspect retrieved profile evidence (RAG transparency)", expanded=False):
        st.caption(
            "These are the profile excerpts supplied to the language model for the "
            "most recent generation. Check whether the retrieval found the right evidence."
        )
        for i, item in enumerate(st.session_state.last_retrieved, start=1):
            st.markdown(f"**{i}. {item['source']}** · reranker score: {item['score']:.3f}")
            st.write(item["text"])

st.divider()
st.caption(
    "Privacy: uploaded document text is processed in this Streamlit session and "
    "retrieved excerpts are sent to Groq when you generate a document. Do not upload "
    "sensitive information unless you are comfortable with that processing. "
    "This prototype does not persist a profile database between sessions."
)
