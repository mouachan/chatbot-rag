import gc
import logging
import os
import tempfile
from typing import List, Optional

import httpx
from bs4 import BeautifulSoup

_logger = logging.getLogger(__name__)


class DocumentProcessor:
    """
    Handles document parsing (PDF, DOCX, TXT, MD, URL) and text chunking.
    Uses Docling with pypdfium2 backend for PDF parsing (lightweight).
    Requires DOCFLOW_PDF_BACKEND=pypdfium2 env var set before import.
    """

    def parse_file(self, file_path: str, mime_type: Optional[str] = None) -> str:
        """Extract text from a file based on its mime type or extension."""
        if mime_type is None:
            mime_type = self._guess_mime_type(file_path)

        if mime_type == "application/pdf":
            return self._parse_pdf(file_path)
        elif mime_type in (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/msword",
        ):
            return self._parse_docx(file_path)
        elif mime_type.startswith("text/"):
            return self._parse_text(file_path)
        else:
            return self._parse_text(file_path)

    def parse_pdf_to_chunks(self, file_path: str) -> List[str]:
        """Parse PDF with Docling and return chunks using HierarchicalChunker.
        This combines parsing + chunking in one step for better semantic chunking."""
        from docling.document_converter import DocumentConverter, PdfFormatOption
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.datamodel.base_models import InputFormat
        from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
        from docling_core.transforms.chunker import HierarchicalChunker

        _logger.info(f"Parsing PDF with Docling (pypdfium2 backend): {file_path}")

        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = False
        pipeline_options.do_table_structure = False
        pipeline_options.generate_page_images = False
        pipeline_options.generate_picture_images = False

        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=pipeline_options,
                    backend=PyPdfiumDocumentBackend,
                ),
            }
        )

        result = converter.convert(file_path)
        doc = result.document
        text = doc.export_to_markdown()
        _logger.info(f"  PDF parsed: {len(text)} chars extracted")

        # Chunk using Docling's HierarchicalChunker (semantic aware)
        MIN_CHUNK_LENGTH = 50
        chunker = HierarchicalChunker()
        raw_chunks = [chunk.text for chunk in chunker.chunk(doc)]
        chunks = [c for c in raw_chunks if len(c.strip()) >= MIN_CHUNK_LENGTH]
        _logger.info(f"  HierarchicalChunker: {len(raw_chunks)} raw, {len(chunks)} after filtering (<{MIN_CHUNK_LENGTH} chars removed)")

        # Free Docling resources
        del result, doc, converter, chunker, text
        gc.collect()
        _logger.info("  Docling resources freed")

        return chunks

    def _guess_mime_type(self, file_path: str) -> str:
        ext = os.path.splitext(file_path)[1].lower()
        mime_map = {
            ".pdf": "application/pdf",
            ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            ".doc": "application/msword",
            ".txt": "text/plain",
            ".md": "text/markdown",
            ".html": "text/html",
            ".htm": "text/html",
        }
        return mime_map.get(ext, "text/plain")

    def _parse_pdf(self, file_path: str) -> str:
        """Parse PDF to text using Docling with pypdfium2 backend."""
        from docling.document_converter import DocumentConverter, PdfFormatOption
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.datamodel.base_models import InputFormat
        from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend

        _logger.info(f"Parsing PDF with Docling (pypdfium2 backend): {file_path}")

        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = False
        pipeline_options.do_table_structure = False
        pipeline_options.generate_page_images = False
        pipeline_options.generate_picture_images = False

        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(
                    pipeline_options=pipeline_options,
                    backend=PyPdfiumDocumentBackend,
                ),
            }
        )

        result = converter.convert(file_path)
        text = result.document.export_to_markdown()
        _logger.info(f"  PDF parsed: {len(text)} chars extracted")

        # Free Docling resources
        del result, converter
        gc.collect()
        _logger.info("  Docling resources freed")

        return text

    def _parse_docx(self, file_path: str) -> str:
        from docx import Document

        doc = Document(file_path)
        text_parts = []
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                text_parts.append(paragraph.text)
        return "\n\n".join(text_parts)

    def _parse_text(self, file_path: str) -> str:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()

    async def parse_url(self, url: str) -> str:
        """Fetch a URL and extract text content from HTML."""
        async with httpx.AsyncClient(follow_redirects=True, timeout=120.0) as client:
            response = await client.get(url)
            response.raise_for_status()

        content_type = response.headers.get("content-type", "")
        if "pdf" in content_type:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(response.content)
                tmp_path = tmp.name
            try:
                return self._parse_pdf(tmp_path)
            finally:
                os.unlink(tmp_path)

        # Parse as HTML
        soup = BeautifulSoup(response.text, "lxml")
        for element in soup(["script", "style", "nav", "header", "footer"]):
            element.decompose()
        text = soup.get_text(separator="\n")
        lines = [line.strip() for line in text.splitlines()]
        text = "\n".join(line for line in lines if line)
        return text

    def chunk_text(
        self,
        text: str,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> List[str]:
        """Split text into overlapping chunks."""
        if not text or not text.strip():
            return []

        chunks = []
        start = 0
        text_len = len(text)

        while start < text_len:
            end = start + chunk_size

            if end < text_len:
                boundary = text.rfind("\n\n", start, end)
                if boundary == -1 or boundary <= start:
                    boundary = text.rfind(". ", start, end)
                if boundary == -1 or boundary <= start:
                    boundary = text.rfind(" ", start, end)
                if boundary > start:
                    end = boundary + 1

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            start = end - chunk_overlap
            if start >= text_len:
                break

        return chunks
