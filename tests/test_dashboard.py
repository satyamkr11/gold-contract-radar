from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_bundled_dashboard_all_tabs_start_without_errors():
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=35).run()
    assert not app.exception
    assert len(app.tabs) == 5
    assert any("open or unresolved positions" in w.value for w in app.warning)
