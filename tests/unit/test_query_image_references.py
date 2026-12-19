from types import SimpleNamespace

from scripts import query


def test_print_source_image_references_preserves_answer_source_number(monkeypatch, capsys):
    class FakeImageStorage:
        def __init__(self, **kwargs):
            pass

        def list_images(self, collection=None):
            return [
                {
                    "image_id": "hizen_p12_img1",
                    "file_path": "/tmp/hizen image.png",
                    "page_num": 12,
                }
            ]

        def close(self):
            pass

    monkeypatch.setattr(query, "ImageStorage", FakeImageStorage)
    results = [SimpleNamespace(text="No image") for _ in range(4)]
    results.append(SimpleNamespace(text="Ship [IMAGE: hizen_p12_img1]"))

    query._print_source_image_references(results, "default")

    output = capsys.readouterr().out
    assert "[Source 5] image_id=hizen_p12_img1, page 12" in output
    assert "file=/tmp/hizen image.png" in output
    assert "view: open '/tmp/hizen image.png'" in output