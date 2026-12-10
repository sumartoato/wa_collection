"""Hierarki exception aplikasi.

Kode di lapisan bawah (database, file JSON, LLM, WhatsApp) menangkap exception library
(sqlite3.Error, psycopg.Error, json.JSONDecodeError, httpx.HTTPError, ...) lalu melempar salah satu
kelas di bawah dengan pesan yang jelas dan `raise ... from e` (stack trace asli tetap tersimpan di log).
Lapisan HTTP (app/main.py) memetakan kelas ini ke status code + respons JSON yang konsisten,
tanpa membocorkan detail internal ke klien.
"""


class AppError(Exception):
    status_code = 500
    code = "internal_error"
    public_message = "Terjadi kesalahan internal. Silakan coba lagi."

    def __init__(self, message: str, *, context: dict | None = None):
        super().__init__(message)
        self.message = message
        self.context = context or {}


class DatabaseError(AppError):
    """Koneksi gagal, query error, constraint dilanggar, migration gagal."""

    status_code = 503
    code = "database_error"
    public_message = "Layanan database sedang terganggu. Silakan coba lagi beberapa saat lagi."


class JsonDataError(AppError):
    """JSON rusak, tidak bisa dibaca, atau strukturnya tidak sesuai (body request maupun file)."""

    status_code = 400
    code = "invalid_json"
    public_message = "Data JSON tidak valid."


class ExternalServiceError(AppError):
    """Layanan luar gagal: LLM, WhatsApp Cloud API, WAHA, embedding API."""

    status_code = 502
    code = "external_service_error"
    public_message = "Layanan eksternal sedang terganggu. Silakan coba lagi beberapa saat lagi."

    def __init__(self, service: str, message: str, *, context: dict | None = None):
        super().__init__(f"{service}: {message}", context={"service": service, **(context or {})})
        self.service = service
