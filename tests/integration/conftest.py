import os

import pytest


@pytest.fixture(scope="session")
def base_url() -> str:
    return os.environ.get("API_URL", "http://localhost:8000")
