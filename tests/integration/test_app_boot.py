"""The Streamlit pages run without exceptions (T17), as the Space serves them."""

from streamlit.testing.v1 import AppTest

from tests._assets import ROOT, TRANSFORMER, requires_files

APP = str(ROOT / "frontend/app.py")


def _run_app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=300).run()


def test_home_page_runs_without_exceptions():
    at = _run_app()
    assert not at.exception, [e.value for e in at.exception]
    labels = [m.label for m in at.metric]
    assert "Cough detector AUC (clean test)" in labels


def test_insights_page_runs_without_exceptions():
    at = _run_app()
    at.switch_page("pages/insights.py").run()
    assert not at.exception, [e.value for e in at.exception]


@requires_files(TRANSFORMER)
def test_demo_mode_report_is_labelled_simulated_and_illustrative():
    at = _run_app()
    at.switch_page("pages/insights.py").run()
    button = next(b for b in at.button if b.label == "Generate Demo Insight")
    button.click().run()
    assert not at.exception, [e.value for e in at.exception]
    text = " ".join(m.value for m in at.markdown)
    assert "Simulated 30-day context (selected class)" in text
    assert "Evidence source: **illustrative**" in text
