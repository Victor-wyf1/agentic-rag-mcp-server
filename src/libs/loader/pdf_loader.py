"""PDF Loader implementation using MarkItDown.

This module implements PDF parsing with image extraction support,
converting PDFs to standardized Markdown format with image placeholders.

Features:
- Text extraction and Markdown conversion via MarkItDown
- Image extraction and storage
- Image placeholder insertion with metadata tracking
- Graceful degradation if image extraction fails
"""

from __future__ import annotations

import hashlib
import logging
import unicodedata
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from markitdown import MarkItDown
    MARKITDOWN_AVAILABLE = True
except ImportError:
    MARKITDOWN_AVAILABLE = False

try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False

from PIL import Image
import io

from src.core.types import Document
from src.libs.loader.base_loader import BaseLoader

logger = logging.getLogger(__name__)


class PDFQualityError(ValueError):
    """Raised when sampled PDF text is too sparse or contains invalid characters."""


def assess_pdf_text_quality(
    page_texts: List[str],
    minimum_valid_char_ratio: float = 0.8,
    minimum_chars_per_page: int = 20,
) -> Dict[str, Any]:
    """Reject scanned or badly decoded PDFs using sampled native text."""
    if (
        isinstance(minimum_valid_char_ratio, bool)
        or not isinstance(minimum_valid_char_ratio, (int, float))
        or not 0 < minimum_valid_char_ratio <= 1
    ):
        raise ValueError("minimum_valid_char_ratio must be greater than 0 and at most 1")
    if (
        isinstance(minimum_chars_per_page, bool)
        or not isinstance(minimum_chars_per_page, int)
        or minimum_chars_per_page < 0
    ):
        raise ValueError("minimum_chars_per_page must be non-negative")

    chars = [char for text in page_texts for char in text if not char.isspace()]
    valid_chars = sum(
        unicodedata.category(char)[0] in {"L", "N", "P", "S", "M"}
        and char != "\ufffd"
        for char in chars
    )
    total_chars = len(chars)
    valid_ratio = valid_chars / total_chars if total_chars else 0.0
    average_chars_per_page = total_chars / len(page_texts) if page_texts else 0.0

    stats = {
        "sampled_pages": len(page_texts),
        "total_chars": total_chars,
        "valid_chars": valid_chars,
        "valid_char_ratio": valid_ratio,
        "average_chars_per_page": average_chars_per_page,
        "minimum_valid_char_ratio": minimum_valid_char_ratio,
        "minimum_chars_per_page": minimum_chars_per_page,
    }

    if (
        average_chars_per_page < minimum_chars_per_page
        or valid_ratio < minimum_valid_char_ratio
    ):
        raise PDFQualityError(
            "PDF 文档质量不达标，请检查后重新上传。"
            f"预检抽样 {len(page_texts)} 页：有效字符率 {valid_ratio:.1%}"
            f"（要求至少 {minimum_valid_char_ratio:.0%}），"
            f"平均每页 {average_chars_per_page:.0f} 个非空白字符"
            f"（要求至少 {minimum_chars_per_page}）。"
        )

    return stats


class PdfLoader(BaseLoader):
    """PDF Loader using MarkItDown for text extraction and Markdown conversion.
    
    This loader:
    1. Extracts text from PDF and converts to Markdown
    2. Extracts images and saves to data/images/{doc_hash}/
    3. Inserts image placeholders in the format [IMAGE: {image_id}]
    4. Records image metadata in Document.metadata.images
    
    Configuration:
        extract_images: Enable/disable image extraction (default: True)
        image_storage_dir: Base directory for image storage (default: data/images)
    
    Graceful Degradation:
        If image extraction fails, logs warning and continues with text-only parsing.
    """
    
    def __init__(
        self,
        extract_images: bool = True,
        image_storage_dir: str | Path = "data/images",
        minimum_valid_char_ratio: float = 0.8,
        sample_pages: int = 5,
        minimum_chars_per_page: int = 20,
    ):
        """Initialize PDF Loader.
        
        Args:
            extract_images: Whether to extract images from PDFs.
            image_storage_dir: Base directory for storing extracted images.
        """
        if not MARKITDOWN_AVAILABLE:
            raise ImportError(
                "MarkItDown is required for PdfLoader. "
                "Install with: pip install markitdown"
            )
        
        self.extract_images = extract_images
        self.image_storage_dir = Path(image_storage_dir)
        self.minimum_valid_char_ratio = minimum_valid_char_ratio
        self.sample_pages = sample_pages
        self.minimum_chars_per_page = minimum_chars_per_page
        self._markitdown = MarkItDown()
    
    def load(self, file_path: str | Path) -> Document:
        """Load and parse a PDF file.
        
        Args:
            file_path: Path to the PDF file.
            
        Returns:
            Document with Markdown text and metadata.
            
        Raises:
            FileNotFoundError: If the PDF file doesn't exist.
            ValueError: If the file is not a valid PDF.
            RuntimeError: If parsing fails critically.
        """
        # Validate file
        path = self._validate_file(file_path)
        if path.suffix.lower() != '.pdf':
            raise ValueError(f"File is not a PDF: {path}")

        quality_stats = self._preflight_quality(path)
        
        # Compute document hash for unique ID and image directory
        doc_hash = self._compute_file_hash(path)
        doc_id = f"doc_{doc_hash[:16]}"
        
        # Convert each physical page independently so provenance never depends
        # on text matching, printed footers, or an image's position.
        pages = []
        try:
            with fitz.open(path) as pdf, tempfile.TemporaryDirectory() as temp_dir:
                for index in range(len(pdf)):
                    page_path = Path(temp_dir) / f"page-{index + 1}.pdf"
                    with fitz.open() as single_page:
                        single_page.insert_pdf(pdf, from_page=index, to_page=index)
                        single_page.save(page_path)
                    result = self._markitdown.convert(str(page_path))
                    text = result.text_content if hasattr(result, "text_content") else str(result)
                    pages.append({"page_num": index + 1, "text": text})
        except Exception as e:
            raise RuntimeError(f"PDF parsing failed: {e}") from e

        metadata: Dict[str, Any] = {
            "source_path": str(path),
            "doc_type": "pdf",
            "doc_hash": doc_hash,
            "pdf_quality": quality_stats,
            "page_number_basis": "pdf_physical_1_based",
        }
        text_content = "\n\n".join(page["text"] for page in pages)
        title = self._extract_title(text_content)
        if title:
            metadata["title"] = title
        if self.extract_images:
            try:
                text_content, images_metadata = self._extract_and_process_images(
                    path, text_content, doc_hash, pages=pages
                )
                if images_metadata:
                    metadata["images"] = images_metadata
            except Exception as e:
                logger.warning(f"Image extraction failed for {path}: {e}")
        # Offsets refer to the final document text, including image placeholders.
        text_content = "\n\n".join(page["text"] for page in pages)
        offset = 0
        spans = []
        for page in pages:
            spans.append({"page_num": page["page_num"], "start": offset,
                          "end": offset + len(page["text"])})
            offset += len(page["text"]) + 2
        metadata["page_spans"] = spans

        return Document(
            id=doc_id,
            text=text_content,
            metadata=metadata
        )

    def _preflight_quality(self, pdf_path: Path) -> Dict[str, Any]:
        if not PYMUPDF_AVAILABLE:
            raise RuntimeError(
                "PDF 文档质量预检需要 PyMuPDF。请安装项目依赖后重试。"
            )

        try:
            with fitz.open(pdf_path) as pdf:
                page_texts = [
                    pdf[index].get_text("text")
                    for index in range(min(len(pdf), self.sample_pages))
                ]
        except Exception as exc:
            raise PDFQualityError(f"无法预检 PDF 文本质量：{exc}") from exc

        return assess_pdf_text_quality(
            page_texts,
            minimum_valid_char_ratio=self.minimum_valid_char_ratio,
            minimum_chars_per_page=self.minimum_chars_per_page,
        )
    
    def _compute_file_hash(self, file_path: Path) -> str:
        """Compute SHA256 hash of file content.
        
        Args:
            file_path: Path to file.
            
        Returns:
            Hex string of SHA256 hash.
        """
        sha256 = hashlib.sha256()
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                sha256.update(chunk)
        return sha256.hexdigest()
    
    def _extract_title(self, text: str) -> Optional[str]:
        """Extract title from first Markdown heading or first non-empty line.
        
        Args:
            text: Markdown text content.
            
        Returns:
            Title string if found, None otherwise.
        """
        lines = text.split('\n')
        
        # First try to find a markdown heading
        for line in lines[:20]:  # Check first 20 lines
            line = line.strip()
            if line.startswith('# '):
                return line[2:].strip()
        
        # Fallback: use first non-empty line as title
        for line in lines[:10]:
            line = line.strip()
            if line and len(line) > 0:
                return line
        
        return None
    
    def _extract_and_process_images(
        self,
        pdf_path: Path,
        text_content: str,
        doc_hash: str,
        pages: Optional[List[Dict[str, Any]]] = None,
    ) -> tuple[str, List[Dict[str, Any]]]:
        """Extract images from PDF and insert placeholders.
        
        Uses PyMuPDF to extract images, save them to disk, and insert
        placeholders in the text content.
        
        Args:
            pdf_path: Path to PDF file.
            text_content: Extracted text content.
            doc_hash: Document hash for image directory.
            
        Returns:
            Tuple of (modified_text, images_metadata_list)
        """
        if not self.extract_images:
            logger.debug(f"Image extraction disabled for {pdf_path}")
            return text_content, []
        
        if not PYMUPDF_AVAILABLE:
            logger.warning(f"PyMuPDF not available, skipping image extraction for {pdf_path}")
            return text_content, []
        
        images_metadata = []
        modified_text = text_content
        
        try:
            # Create image storage directory
            image_dir = self.image_storage_dir / doc_hash
            image_dir.mkdir(parents=True, exist_ok=True)
            
            # Open PDF with PyMuPDF
            doc = fitz.open(pdf_path)
            
            # Track text offset for placeholder insertion
            text_offset = 0
            
            for page_num in range(len(doc)):
                page = doc[page_num]
                image_list = page.get_images(full=True)
                
                for img_index, img_info in enumerate(image_list):
                    try:
                        # Extract image
                        xref = img_info[0]
                        base_image = doc.extract_image(xref)
                        image_bytes = base_image["image"]
                        image_ext = base_image["ext"]
                        
                        # Generate image ID and filename
                        image_id = self._generate_image_id(doc_hash, page_num + 1, img_index + 1)
                        image_filename = f"{image_id}.{image_ext}"
                        image_path = image_dir / image_filename
                        
                        # Save image
                        with open(image_path, "wb") as img_file:
                            img_file.write(image_bytes)
                        
                        # Get image dimensions
                        try:
                            img = Image.open(io.BytesIO(image_bytes))
                            width, height = img.size
                        except Exception:
                            width, height = 0, 0
                        
                        # Create placeholder
                        placeholder = f"[IMAGE: {image_id}]"
                        
                        if pages is None:
                            raise ValueError("Image placement requires physical page boundaries")
                        page_content = pages[page_num]
                        insert_position = sum(len(p["text"]) + 2 for p in pages[:page_num])
                        insert_position += len(page_content["text"])
                        page_content["text"] += f"\n{placeholder}\n"
                        modified_text = "\n\n".join(p["text"] for p in pages)
                        
                        # Convert path to be relative to project root or absolute
                        try:
                            relative_path = image_path.relative_to(Path.cwd())
                        except ValueError:
                            # If not in cwd, use absolute path
                            relative_path = image_path.absolute()
                        
                        # Record metadata
                        image_metadata = {
                            "id": image_id,
                            "path": str(relative_path),
                            "page": page_num + 1,
                            "text_offset": insert_position + 1,  # +1 for newline
                            "text_length": len(placeholder),
                            "position": {
                                "width": width,
                                "height": height,
                                "page": page_num + 1,
                                "index": img_index
                            }
                        }
                        images_metadata.append(image_metadata)
                        
                        logger.debug(f"Extracted image {image_id} from page {page_num + 1}")
                        
                    except Exception as e:
                        logger.warning(f"Failed to extract image {img_index} from page {page_num + 1}: {e}")
                        continue
            
            doc.close()
            
            if images_metadata:
                logger.info(f"Extracted {len(images_metadata)} images from {pdf_path}")
            else:
                logger.debug(f"No images found in {pdf_path}")
            
            return modified_text, images_metadata
            
        except Exception as e:
            logger.warning(f"Image extraction failed for {pdf_path}: {e}")
            # Graceful degradation: return original text without images
            return text_content, []
    
    @staticmethod
    def _generate_image_id(doc_hash: str, page: int, sequence: int) -> str:
        """Generate unique image ID.
        
        Args:
            doc_hash: Document hash.
            page: Page number (0-based).
            sequence: Image sequence on page (0-based).
            
        Returns:
            Unique image ID string.
        """
        return f"{doc_hash[:8]}_{page}_{sequence}"
