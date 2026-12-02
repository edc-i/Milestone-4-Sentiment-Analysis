import csv
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_FILE = DATA_DIR / "reviews.csv"
DATA_URL = "https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip"


def decode_line(line):
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return line.decode(encoding).strip()
        except UnicodeDecodeError:
            continue
    return line.decode("utf-8", errors="replace").strip()


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if OUTPUT_FILE.exists():
        print(f"Dataset already exists: {OUTPUT_FILE}")
        return

    print("Downloading the UCI sentiment dataset...")
    with urlopen(DATA_URL, timeout=60) as response:
        archive_bytes = response.read()

    rows = []
    with ZipFile(BytesIO(archive_bytes)) as archive:
        for filename in archive.namelist():
            if not filename.lower().endswith("_labelled.txt"):
                continue

            source = Path(filename).name.replace("_labelled.txt", "")
            with archive.open(filename) as source_file:
                for line in source_file:
                    parts = decode_line(line).rsplit("\t", 1)
                    if len(parts) != 2:
                        continue

                    text, score = parts
                    if score == "1":
                        label = "positive"
                    elif score == "0":
                        label = "negative"
                    else:
                        continue

                    rows.append([text, label, source])

    if not rows:
        raise ValueError("The downloaded archive contained no labeled examples.")

    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(["text", "label", "source"])
        writer.writerows(rows)

    print(f"Created: {OUTPUT_FILE}")
    print(f"Saved {len(rows)} labeled examples.")


if __name__ == "__main__":
    main()
