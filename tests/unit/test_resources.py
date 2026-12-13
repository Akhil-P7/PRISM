"""Status badges must reflect what actually loaded."""

import pytest

from frontend import resources
from retrieval.ratm_pipeline import RATMPipeline


@pytest.fixture
def fresh_pipeline_cache():
    resources.load_ratm_pipeline.clear()
    yield
    resources.load_ratm_pipeline.clear()


def test_index_load_failure_is_reported_and_not_retried(
    monkeypatch, fresh_pipeline_cache
):
    def broken_engine(self):
        raise RuntimeError("corrupt index")

    monkeypatch.setattr(resources, "usable_file", lambda path: True)
    monkeypatch.setattr(RATMPipeline, "_get_retrieval_engine", broken_engine)
    monkeypatch.setattr(
        "backend.services.retrieval_service.is_index_loaded", lambda: False
    )

    pipeline = resources.load_ratm_pipeline()
    assert pipeline.retrieval_load_error == "corrupt index"
    assert pipeline._use_retrieval is False

    loaded, message = resources.resource_status()["TurboVec index"]
    assert loaded is False
    assert message == "Not loaded: corrupt index"
