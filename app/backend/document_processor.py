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
            # Fallback: try as text
            return self._parse_text(file_path)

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
        from PyPDF2 import PdfReader

        reader = PdfReader(file_path)
        text_parts = []
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
        return "\n\n".join(text_parts)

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
            # Save to temp file and parse as PDF
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(response.content)
                tmp_path = tmp.name
            try:
                return self._parse_pdf(tmp_path)
            finally:
                os.unlink(tmp_path)

        # Parse as HTML
        soup = BeautifulSoup(response.text, "lxml")

        # Remove script and style elements
        for element in soup(["script", "style", "nav", "header", "footer"]):
            element.decompose()

        # Get text
        text = soup.get_text(separator="\n")

        # Clean up whitespace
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
                # Try to break at a paragraph boundary
                boundary = text.rfind("\n\n", start, end)
                if boundary == -1 or boundary <= start:
                    # Try sentence boundary
                    boundary = text.rfind(". ", start, end)
                if boundary == -1 or boundary <= start:
                    # Try word boundary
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
