"""conftest.py — Reset Motor singleton before each async test to avoid event-loop conflicts."""
import pytest


@pytest.fixture(autouse=True)
def reset_motor_singleton():
    """Reset the Motor client singleton before each test so it binds to the current event loop."""
    import backend.app.db.mongodb as mongo_module
    mongo_module._client = None
    mongo_module._db = None
    yield
    mongo_module._client = None
    mongo_module._db = None
