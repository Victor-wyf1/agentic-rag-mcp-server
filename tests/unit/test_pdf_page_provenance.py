"""Regression coverage for physical page provenance, independent of footers."""
import io
from unittest.mock import Mock

import fitz
from PIL import Image

from src.core.types import Document
from src.ingestion.chunking.document_chunker import DocumentChunker
from src.libs.loader.pdf_loader import PdfLoader


def make_chunker():
    chunker = DocumentChunker.__new__(DocumentChunker)
    chunker._splitter = Mock()
    chunker._splitter.split_text.side_effect = lambda text: [text.strip()]
    return chunker


def test_pages_images_and_blank_page(tmp_path):
    path = tmp_path / 'pages.pdf'
    image = io.BytesIO()
    Image.new('RGB', (20, 20), 'red').save(image, format='PNG')
    with fitz.open() as pdf:
        for number in range(1, 4):
            page = pdf.new_page()
            if number != 2:
                page.insert_text((40, 40), f'Unique page {number}. Repeated footer text for provenance test.')
                page.insert_image(fitz.Rect(40, 80, 60, 100), stream=image.getvalue())
        pdf.save(path)
    loader = PdfLoader(image_storage_dir=tmp_path / 'images')
    document = loader.load(path)
    chunks = make_chunker().split_document(document)
    assert [c.metadata['page_num'] for c in chunks] == [1, 3]
    assert len(document.metadata['page_spans']) == 3
    for chunk in chunks:
        page = chunk.metadata['page_num']
        assert f'Unique page {page}' in chunk.text
        assert chunk.metadata['page'] == page
        assert 'page_spans' not in chunk.metadata
        assert chunk.metadata['images']
        assert all(image['page'] == page for image in chunk.metadata['images'])
    for image in document.metadata['images']:
        start = image['text_offset']
        assert document.text[start:start + image['text_length']] == f"[IMAGE: {image['id']}]"
    text_only = loader.__class__(extract_images=False).load(path)
    assert [c.metadata['page_num'] for c in make_chunker().split_document(text_only)] == [1, 3]


def test_repeated_text_uses_page_boundaries():
    doc = Document(id='repeat', text='same\n\nsame', metadata={
        'source_path': 'repeat.pdf',
        'page_spans': [{'page_num': 1, 'start': 0, 'end': 4},
                       {'page_num': 2, 'start': 6, 'end': 10}],
    })
    chunks = make_chunker().split_document(doc)
    assert [c.metadata['page_num'] for c in chunks] == [1, 2]
    assert chunks[0].id != chunks[1].id


def test_image_page_is_not_guessed_as_text_page():
    doc = Document(id='legacy', text='Text [IMAGE: picture]', metadata={
        'source_path': 'legacy.pdf', 'images': [{'id': 'picture', 'page': 9}],
    })
    chunk = make_chunker().split_document(doc)[0]
    assert 'page_num' not in chunk.metadata
    assert chunk.metadata['images'][0]['page'] == 9
