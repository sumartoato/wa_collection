import os

import pytest

# Test tidak menulis file log ke logs/ (console saja). Di-set sebelum app.main di-import oleh test.
os.environ.setdefault("LOG_DIR", "-")


@pytest.fixture(autouse=True)
def _env_bersih(monkeypatch):
    """app.main memuat .env developer; kosongkan setting yang mengubah perilaku agar test deterministik."""
    for k in ("GUEST_MODE", "GUEST_DAILY_LIMIT", "WAHA_WEBHOOK_SECRET", "WHATSAPP_APP_SECRET", "WAHA_URL",
              "WHATSAPP_TOKEN", "WHATSAPP_PHONE_NUMBER_ID"):
        monkeypatch.delenv(k, raising=False)
