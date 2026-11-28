import os
import tempfile

# Configure before any app module reads settings: no Azure credentials, isolated storage.
os.environ.setdefault("DETECTOR_BACKEND", "opencv")
os.environ.setdefault("STORAGE_ROOT", tempfile.mkdtemp(prefix="pdfcleaner-test-"))
os.environ.setdefault("LOG_LEVEL", "WARNING")
