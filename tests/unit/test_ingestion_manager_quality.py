from types import SimpleNamespace

from src.core import settings as settings_module
from src.core import trace as trace_module
from src.ingestion import pipeline as pipeline_module
from src.observability.dashboard.pages import ingestion_manager


def test_ingestion_manager_displays_pdf_quality_rejection(monkeypatch):
    message = "PDF 文档质量不达标，请检查后重新上传。"
    errors = []
    successes = []

    class FakeProgress:
        def progress(self, *args, **kwargs):
            pass

    class FakeStatus:
        def caption(self, *args, **kwargs):
            pass

        def error(self, text):
            errors.append(text)

        def success(self, text):
            successes.append(text)

    class FakeTrace:
        def __init__(self, trace_type):
            self.metadata = {}

    class FakeTraceCollector:
        def collect(self, trace):
            pass

    class FakePipeline:
        def __init__(self, settings, collection):
            pass

        def run(self, **kwargs):
            return SimpleNamespace(success=False, error=message)

    monkeypatch.setattr(settings_module, "load_settings", lambda: object())
    monkeypatch.setattr(trace_module, "TraceContext", FakeTrace)
    monkeypatch.setattr(trace_module, "TraceCollector", FakeTraceCollector)
    monkeypatch.setattr(pipeline_module, "IngestionPipeline", FakePipeline)

    upload = SimpleNamespace(name="bad.pdf", getbuffer=lambda: b"pdf")
    ingestion_manager._run_ingestion(upload, "default", FakeProgress(), FakeStatus())

    assert errors == [message]
    assert not successes