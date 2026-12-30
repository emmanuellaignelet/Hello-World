"""Mini pipeline RAG (Retrieval-Augmented Generation) avec l'API Mistral.

Étapes : extraction de documents Markdown ou Word -> découpage en extraits ->
embeddings (mistral-embed) -> recherche par similarité cosinus -> génération
d'une réponse ancrée sur les extraits (modèle de chat Mistral).

Le corpus de démonstration fourni est fictif.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np

try:  # SDK mistralai 1.x / 2.x
    from mistralai import Mistral
except ImportError:  # SDK mistralai >= 3.x
    from mistralai.client import Mistral

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "documents"
CACHE_DIR = ROOT / "results" / "cache"

CHUNK_SIZE = 700
CHUNK_OVERLAP = 120

SYSTEM_PROMPT = """Tu es un assistant documentaire.
Règles strictes :
- Réponds UNIQUEMENT à partir des extraits de documents fournis dans le message utilisateur.
- Si l'information ne figure pas dans les extraits, dis clairement que tu ne la trouves pas dans les documents, sans rien inventer.
- Cite le nom du document source après chaque information utilisée, entre parenthèses.
- Réponds en français, de manière concise (5 lignes maximum)."""


@dataclass
class Chunk:
    doc: str
    chunk_id: int
    text: str


def _document_files(data_dir: Path) -> list[Path]:
    return sorted(
        file
        for file in Path(data_dir).iterdir()
        if file.is_file() and file.suffix.lower() in {".md", ".docx"}
    )


def _read_docx(file: Path) -> str:
    namespace = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    try:
        with ZipFile(file) as archive:
            root = ET.fromstring(archive.read("word/document.xml"))
    except (BadZipFile, KeyError, ET.ParseError) as error:
        raise ValueError(f"Document Word invalide : {file}") from error
    paragraphs = [
        "".join(node.text or "" for node in paragraph.findall(".//w:t", namespace)).strip()
        for paragraph in root.findall(".//w:p", namespace)
    ]
    text = "\n\n".join(paragraph for paragraph in paragraphs if paragraph)
    if not text:
        raise ValueError(f"Aucun texte extractible dans {file}")
    return text


def _read_document(file: Path) -> str:
    if file.suffix.lower() == ".docx":
        return _read_docx(file)
    return file.read_text(encoding="utf-8")


def chunk_text(text: str, doc: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[Chunk]:
    """Découpe un texte en fenêtres de caractères chevauchantes, alignées sur les mots."""
    text = " ".join(text.split())
    chunks: list[Chunk] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            space = text.rfind(" ", start + chunk_size - 60, end)
            if space != -1:
                end = space
        part = text[start:end].strip()
        if part:
            chunks.append(Chunk(doc=doc, chunk_id=len(chunks), text=part))
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
        space = text.find(" ", start, start + 60)
        if space != -1:
            start = space + 1
    return chunks


class MiniRAG:
    def __init__(self, chat_model: str | None = None, embed_model: str = "mistral-embed") -> None:
        self.client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])
        self.chat_model = chat_model or os.environ.get("MISTRAL_CHAT_MODEL", "mistral-small-latest")
        self.embed_model = embed_model
        self.chunks: list[Chunk] = []
        self.vectors: np.ndarray | None = None
        self.embed_tokens = 0

    def load_documents(self, data_dir: Path = DATA_DIR) -> int:
        files = _document_files(data_dir)
        if not files:
            raise FileNotFoundError(f"Aucun document .md ou .docx dans {data_dir}")
        self.chunks = [
            chunk
            for file in files
            for chunk in chunk_text(_read_document(file), file.name)
        ]
        return len(files)

    def embed(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            response = self.client.embeddings.create(
                model=self.embed_model, inputs=texts[i : i + batch_size]
            )
            for item in sorted(response.data, key=lambda d: d.index):
                vectors.append(item.embedding)
            usage = getattr(response, "usage", None)
            if usage is not None:
                self.embed_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
        return np.asarray(vectors, dtype=np.float32)

    def _fingerprint(self, data_dir: Path) -> str:
        digest = hashlib.sha256()
        for file in _document_files(data_dir):
            digest.update(file.name.encode())
            digest.update(_read_document(file).encode())
        digest.update(f"{CHUNK_SIZE}-{CHUNK_OVERLAP}-{self.embed_model}".encode())
        return digest.hexdigest()

    def build_index(self, data_dir: Path = DATA_DIR, use_cache: bool = True) -> None:
        """Indexe les documents, avec cache local pour éviter de ré-embedder à chaque run."""
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        meta_path = CACHE_DIR / "index_meta.json"
        vectors_path = CACHE_DIR / "index_vectors.npy"
        fingerprint = self._fingerprint(data_dir)
        if use_cache and meta_path.exists() and vectors_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("fingerprint") == fingerprint:
                self.chunks = [Chunk(**c) for c in meta["chunks"]]
                self.vectors = np.load(vectors_path)
                return
        self.load_documents(data_dir)
        self.vectors = self.embed([c.text for c in self.chunks])
        meta_path.write_text(
            json.dumps(
                {"fingerprint": fingerprint, "chunks": [asdict(c) for c in self.chunks]},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        np.save(vectors_path, self.vectors)

    def retrieve(self, question: str, top_k: int = 4) -> list[tuple[Chunk, float]]:
        if top_k < 1:
            raise ValueError("top_k doit être supérieur ou égal à 1.")
        if self.vectors is None or not self.chunks:
            raise RuntimeError("Index non construit : appelez build_index() d'abord.")
        query = self.embed([question])[0]
        norms = np.linalg.norm(self.vectors, axis=1) * np.linalg.norm(query)
        scores = (self.vectors @ query) / np.maximum(norms, 1e-12)
        best = np.argsort(-scores)[:top_k]
        return [(self.chunks[i], float(scores[i])) for i in best]

    def answer(
        self,
        question: str,
        top_k: int = 4,
        max_tokens: int = 400,
        hits: list[tuple[Chunk, float]] | None = None,
    ) -> dict:
        if top_k < 1:
            raise ValueError("top_k doit être supérieur ou égal à 1.")
        hits = self.retrieve(question, top_k=top_k) if hits is None else hits[:top_k]
        context = "\n\n".join(
            f"[{chunk.doc} — extrait {chunk.chunk_id + 1}]\n{chunk.text}" for chunk, _ in hits
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Extraits de documents :\n\n{context}\n\nQuestion : {question}",
            },
        ]
        start = time.perf_counter()
        response = self.client.chat.complete(
            model=self.chat_model,
            messages=messages,
            temperature=0.2,
            max_tokens=max_tokens,
        )
        latency = time.perf_counter() - start
        usage = getattr(response, "usage", None)
        return {
            "question": question,
            "answer": response.choices[0].message.content,
            "sources": sorted({chunk.doc for chunk, _ in hits}),
            "retrieved": [
                {"doc": chunk.doc, "chunk_id": chunk.chunk_id, "score": round(score, 4), "text": chunk.text}
                for chunk, score in hits
            ],
            "latency_s": round(latency, 3),
            "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        }
