import os

# Ray starts separate worker processes, which must be able to import the
# test helper modules (e.g. failing_models) to unpickle test models. They
# inherit the environment of the first process that starts Ray, so the
# tests directory is put on PYTHONPATH before any test runs.
# The repository root is added as well, so that the workers find tinyDA when
# it is not installed, also though the tests run in temporary directories.
_tests_dir = os.path.dirname(os.path.abspath(__file__))
_root_dir = os.path.dirname(_tests_dir)
_python_path = os.environ.get("PYTHONPATH", "").split(os.pathsep)
for _dir in (_root_dir, _tests_dir):
    if _dir not in _python_path:
        _python_path.insert(0, _dir)
os.environ["PYTHONPATH"] = os.pathsep.join(p for p in _python_path if p)


import pytest


@pytest.fixture(autouse=True)
def _run_in_tmp_path(tmp_path, monkeypatch):
    """tinyDA.sample() saves a checkpoint in the working directory when
    sampling stops early; keep those out of the repository."""
    monkeypatch.chdir(tmp_path)


# Tests that start Ray are slow (most of the suite's run time), so they only
# run when asked: with --run-ray (as in CI), or when selected with -m ray.


def pytest_addoption(parser):
    parser.addoption(
        "--run-ray", action="store_true", default=False, help="also run the tests that use Ray"
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "ray: the test starts Ray (run with --run-ray or -m ray)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-ray") or "ray" in (config.getoption("markexpr") or ""):
        return
    skip = pytest.mark.skip(reason="uses Ray; run with --run-ray or -m ray")
    for item in items:
        if "ray" in item.keywords:
            item.add_marker(skip)
