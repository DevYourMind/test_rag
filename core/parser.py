import base64
import json
import os
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

import pdfplumber
import fitz
import pandas as pd
from langchain_core.documents import Document


class MultimodalParser:
    """Parse a PDF into LangChain Documents.

    - Extracts: text + tables (as Markdown)
    - Additionally: extracts embedded raster images (and optionally vector diagrams via page render)
      and generates short descriptions using an Ollama vision model (default: llava).
    """

    def __init__(
        self,
        vision_model: str = "llava",
        vision_prompt: str | None = None,
        max_images_per_page: int = 2,
        min_image_area: int = 20_000,
        render_vector_pages: bool = True,
        request_timeout_s: int = 120,
    ):
        self.ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        self.vision_model = vision_model
        self.vision_prompt = vision_prompt or (
            "You are analyzing an image extracted from a PDF document. "
            "Describe what is shown (diagrams, charts, tables, key labels, legends, axes, and notable values). "
            "Be concise and factual."
        )

        self.max_images_per_page = max_images_per_page
        self.min_image_area = min_image_area
        self.render_vector_pages = render_vector_pages
        self.request_timeout_s = request_timeout_s

    # ----------------------------
    # Ollama (vision) call helpers
    # ----------------------------
    def _ollama_generate(self, payload: dict) -> dict | None:
        """Call Ollama /api/generate with stream disabled."""
        url = f"{self.ollama_host}/api/generate"
        payload = dict(payload)
        payload.setdefault("stream", False)

        data = json.dumps(payload).encode("utf-8")
        req = Request(url, data=data, headers={"Content-Type": "application/json"})

        try:
            with urlopen(req, timeout=self.request_timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)
        except (HTTPError, URLError, TimeoutError, json.JSONDecodeError):
            return None

    def _describe_image_bytes(self, image_bytes: bytes) -> str | None:
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        out = self._ollama_generate(
            {
                "model": self.vision_model,
                "prompt": self.vision_prompt,
                "images": [b64],
            }
        )
        if not out:
            return None
        txt = (out.get("response") or "").strip()
        return txt or None

    # ----------------------------
    # Image extraction
    # ----------------------------
    def _extract_embedded_images(self, pdf_doc: fitz.Document, page_index: int) -> list[bytes]:
        """Extract embedded raster images from a page as raw bytes."""
        page = pdf_doc.load_page(page_index)
        images = page.get_images(full=True) or []

        seen_xrefs: set[int] = set()
        out: list[bytes] = []

        for img in images:
            xref = int(img[0])
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)

            try:
                extracted = pdf_doc.extract_image(xref)
            except Exception:
                continue

            image_bytes = extracted.get("image")
            if not image_bytes:
                continue

            w = extracted.get("width")
            h = extracted.get("height")
            if isinstance(w, int) and isinstance(h, int):
                if w * h < self.min_image_area:
                    continue

            out.append(image_bytes)
            if len(out) >= self.max_images_per_page:
                break

        return out

    def _render_page_image(self, pdf_doc: fitz.Document, page_index: int) -> bytes | None:
        """Render the whole page to a PNG (useful for vector diagrams/charts)."""
        try:
            page = pdf_doc.load_page(page_index)
        except Exception:
            return None

        # Only do this when the page likely contains vector drawings (charts/diagrams)
        if not self.render_vector_pages:
            return None

        try:
            drawings = page.get_drawings()  # vector paths
        except Exception:
            drawings = []

        if not drawings:
            return None

        # Render at a moderate resolution, capped by a max dimension.
        try:
            max_dim = max(float(page.rect.width), float(page.rect.height))
            base_scale = 2.0
            target_max_px = 1600.0
            scale = base_scale
            if max_dim * base_scale > target_max_px:
                scale = target_max_px / max_dim

            mat = fitz.Matrix(scale, scale)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            return pix.tobytes("png")
        except Exception:
            return None

    # ----------------------------
    # Main parse
    # ----------------------------
    def parse_pdf(self, file_path: str) -> list[Document]:
        documents: list[Document] = []

        # pdfplumber: text + tables
        # pymupdf: images and page rendering
        pdf_doc = fitz.open(file_path)

        try:
            with pdfplumber.open(file_path) as pdf:
                for i, page in enumerate(pdf.pages):
                    content: list[str] = []

                    text = page.extract_text()
                    if text:
                        content.append(text)

                    tables = page.extract_tables() or []
                    for table in tables:
                        if not table or len(table) < 2:
                            continue
                        try:
                            df = pd.DataFrame(table[1:], columns=table[0])
                            content.append(f"\nTable:\n{df.to_markdown(index=False)}")
                        except Exception:
                            continue

                    # 1) Embedded raster images
                    image_bytes_list = self._extract_embedded_images(pdf_doc, i)
                    image_descriptions: list[str] = []
                    for b in image_bytes_list:
                        desc = self._describe_image_bytes(b)
                        if desc:
                            image_descriptions.append(desc)

                    # 2) If no embedded images but there are vector drawings, render page and describe
                    if not image_descriptions:
                        rendered = self._render_page_image(pdf_doc, i)
                        if rendered:
                            desc = self._describe_image_bytes(rendered)
                            if desc:
                                image_descriptions.append(desc)

                    for j, desc in enumerate(image_descriptions, start=1):
                        content.append(f"\nImage {j} description:\n{desc}")

                    documents.append(
                        Document(
                            page_content="\n".join(content).strip(),
                            metadata={"source": file_path, "page": i + 1},
                        )
                    )
        finally:
            pdf_doc.close()

        return documents
