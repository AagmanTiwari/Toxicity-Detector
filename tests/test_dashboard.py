from pathlib import Path
from streamlit.testing.v1 import AppTest
import pytest

@pytest.mark.parametrize('page',['Live tester','Bulk CSV','Threshold lab','Review & appeals','Analytics','Project status'])
def test_dashboard_pages_render(page):
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app/dashboard.py')).run(timeout=30)
    app.sidebar.radio[0].set_value(page).run(timeout=30)
    assert not app.exception
