"""One allocated CPU capacity check; no models or datasets are changed."""
from pathlib import Path
from v34 import safe_storage

safe_storage.BASE = Path(__file__).resolve().parent
print(safe_storage.storage_check(0), flush=True)
