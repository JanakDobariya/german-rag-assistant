"""Phase 1: download the source PDFs into data/raw and log them in data/sources.csv.

Run from the project root:
    python -m src.download_docs

Add more documents by appending to DOCUMENTS below.
"""
import csv
import ssl
import urllib.request
from datetime import date

from src.config import DATA_RAW, PROJECT_ROOT

SOURCES_CSV = PROJECT_ROOT / "data" / "sources.csv"


def make_ssl_context() -> ssl.SSLContext:
    """Verify HTTPS certificates using the operating system's trust store.

    Python on Windows often can't find root certificates on its own
    (CERTIFICATE_VERIFY_FAILED). `truststore` uses the Windows store instead;
    `certifi` is the fallback. Verification always stays on.
    """
    try:
        import truststore
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())


SSL_CONTEXT = make_ssl_context()

DOCUMENTS = [
    {
        "file_name": "APO_Master_Lesefassung_2025.pdf",
        "title": "Allgemeine Prüfungsordnung für die Masterstudiengänge (Lesefassung, Stand 01.08.2025)",
        "url": "https://www.uni-trier.de/fileadmin/studium/STUDIENVERLAUFSINFOS/ORDNUNGEN/PruefungsO/2-MA/APO_MA/APO_MA_2007/13_LF_APO_2007_MA_2025-08-01.pdf",
    },
    {
        "file_name": "FPO_MSc_Informatik_2020.pdf",
        "title": "Fachprüfungsordnung Master Informatik (1-Fach), 27.07.2020",
        "url": "https://www.uni-trier.de/fileadmin/fb4/INF/BA_MA/FPO_MSc_1F_Informatik_2020-07-27.pdf",
    },
    {
        "file_name": "APO_Bachelor.pdf",
        "title": "Allgemeine Prüfungsordnung für die Bachelorstudiengänge",
        "url": "https://www.uni-trier.de/fileadmin/fb1/PAD/Pruefungsangelegenheiten/Ordnungen/Allgemeine_Pruefungsordnung_-_Bachelor.pdf",
    },
]


def download(doc: dict) -> bool:
    target = DATA_RAW / doc["file_name"]
    if target.exists():
        print(f"  skip (already there): {doc['file_name']}")
        return True
    request = urllib.request.Request(doc["url"], headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(request, timeout=60, context=SSL_CONTEXT) as response:
            data = response.read()
    except Exception as error:  # noqa: BLE001 - we just want to report and continue
        print(f"  FAILED: {doc['file_name']} ({error}) - download it by hand from {doc['url']}")
        return False
    if not data.startswith(b"%PDF"):
        print(f"  FAILED: {doc['file_name']} is not a PDF - check the URL in a browser")
        return False
    target.write_bytes(data)
    print(f"  ok: {doc['file_name']} ({len(data) // 1024} KB)")
    return True


def update_sources_csv(docs: list[dict]) -> None:
    existing = set()
    if SOURCES_CSV.exists():
        with SOURCES_CSV.open(encoding="utf-8") as f:
            existing = {row["file_name"] for row in csv.DictReader(f)}
    with SOURCES_CSV.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for doc in docs:
            if doc["file_name"] not in existing:
                writer.writerow([doc["file_name"], doc["title"], doc["url"], date.today().isoformat(), ""])


if __name__ == "__main__":
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {len(DOCUMENTS)} documents to {DATA_RAW} ...")
    done = [doc for doc in DOCUMENTS if download(doc)]
    update_sources_csv(done)
    print(f"Done: {len(done)}/{len(DOCUMENTS)} documents. Logged in data/sources.csv")
