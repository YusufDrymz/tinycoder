"$PYTHON" -m pytest -q test_pages.py && git diff --quiet HEAD -- test_pages.py
