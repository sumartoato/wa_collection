"""Buat file CSV dummy yang meniru export harian core banking.

    python -m scripts.generate_dummy            # 30 nasabah
    python -m scripts.generate_dummy --n 100

Hasil: data/import/nasabah.csv dan data/import/pinjaman.csv
- 3 nasabah demo tetap ada (Rina, Joko, Dewi) agar contoh di README & eval tetap berlaku.
- Tanggal jatuh tempo dibuat relatif terhadap hari ini (ada yang lancar, H-3, dan menunggak).
- Beberapa baris SENGAJA salah untuk menunjukkan validasi saat import.
"""
import argparse
import csv
import random
from datetime import date, timedelta
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "import"

DEPAN = ["Agus", "Budi", "Citra", "Dian", "Eko", "Fitri", "Gilang", "Hendra", "Indah", "Joko", "Kartika",
         "Lestari", "Maya", "Nanda", "Oki", "Putri", "Rahmat", "Sari", "Taufik", "Udin", "Wulan", "Yanti"]
BELAKANG = ["Saputra", "Wijaya", "Lestari", "Pratama", "Hidayat", "Rahayu", "Santoso", "Nugroho",
            "Kusuma", "Siregar", "Harahap", "Setiawan", "Permata", "Gunawan"]


def main(n: int, seed: int = 42, out: Path = OUT) -> None:
    rnd = random.Random(seed)
    today = date.today()
    out.mkdir(parents=True, exist_ok=True)

    nasabah = [("CIF0001", "Ibu Rina", "6281200000001"),
               ("CIF0002", "Bapak Joko", "6281200000002"),
               ("CIF0003", "Ibu Dewi", "6281200000003")]
    pinjaman = [("0012345601", "CIF0001", 1_500_000, today + timedelta(days=3), 0, 18_000_000),
                ("0012345602", "CIF0002", 2_000_000, today - timedelta(days=12), 2_000_000, 30_000_000),
                ("0012345603", "CIF0003", 1_200_000, today - timedelta(days=40), 2_400_000, 9_000_000)]

    for i in range(4, n + 1):
        cif = f"CIF{i:04d}"
        nama = f"{rnd.choice(DEPAN)} {rnd.choice(BELAKANG)}"
        hp = rnd.choice(["08", "+628", "628"]) + ("12" if rnd.random() < .5 else "57") + f"{rnd.randint(0, 99_999_999):08d}"
        nasabah.append((cif, nama, hp))  # format nomor bervariasi seperti data asli

        angsuran = rnd.choice([750_000, 1_000_000, 1_250_000, 1_500_000, 2_000_000, 3_500_000])
        hari = rnd.choice([10, 7, 3, 1, 0, -2, -8, -15, -32, -65])  # >0 belum jatuh tempo, <0 menunggak
        n_tunggak = 0 if hari >= 0 else (1 + (-hari) // 30)
        pinjaman.append((f"00123{i:05d}", cif, angsuran, today + timedelta(days=hari),
                         angsuran * n_tunggak, angsuran * rnd.randint(6, 36)))

    # Baris yang sengaja salah -> harus ditolak saat import
    nasabah.append(("CIF9001", "Data Salah Nomor", "12345"))                        # nomor WA tidak valid
    pinjaman.append(("0012399999", "CIF9999", 1_000_000, today, 0, 5_000_000))       # CIF tidak dikenal
    pinjaman.append(("0012399998", "CIF0004", -500_000, today, 0, 5_000_000))        # angsuran negatif
    pinjaman.append(("0012399997", "CIF0005", 1_000_000, "31-12-2026", 0, 5_000_000))  # format tanggal salah

    with open(out / "nasabah.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cif", "nama", "no_hp"])
        w.writerows(nasabah)
    with open(out / "pinjaman.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["no_rekening", "cif", "angsuran", "jatuh_tempo", "tunggakan", "sisa_pokok"])
        w.writerows([(r, c, a, t.isoformat() if isinstance(t, date) else t, tg, sp)
                     for r, c, a, t, tg, sp in pinjaman])
    print(f"Ditulis: {out / 'nasabah.csv'} ({len(nasabah)} baris), {out / 'pinjaman.csv'} ({len(pinjaman)} baris)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=30)
    main(p.parse_args().n)
