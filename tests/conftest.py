import os

# Ray starts separate worker processes, which must be able to import the
# test helper modules (e.g. failing_models) to unpickle test models. They
# inherit the environment of the first process that starts Ray, so the
# tests directory is put on PYTHONPATH before any test runs.
_tests_dir = os.path.dirname(os.path.abspath(__file__))
_python_path = os.environ.get("PYTHONPATH", "")
if _tests_dir not in _python_path.split(os.pathsep):
    os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (_tests_dir, _python_path) if p)
