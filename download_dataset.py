"""Download Kvasir-SEG dataset using requests"""
import os
import sys
import zipfile
import requests

URL = "https://datasets.simula.no/kvasir-seg/Kvasir-SEG.zip"
ZIP_NAME = "Kvasir-SEG.zip"
EXTRACT_DIR = "data"

if not os.path.exists(ZIP_NAME):
    print(f"Downloading {URL} ...")
    try:
        resp = requests.get(URL, verify=False, stream=True, timeout=30)
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        with open(ZIP_NAME, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded * 100 // total
                    sys.stdout.write(f"\r  {downloaded // 1024} / {total // 1024} KB ({pct}%)")
                    sys.stdout.flush()
        print(f"\nSaved to {ZIP_NAME} ({os.path.getsize(ZIP_NAME) // 1024} KB)")
    except Exception as e:
        print(f"\nDownload failed: {e}")
        sys.exit(1)
else:
    print(f"{ZIP_NAME} already exists ({os.path.getsize(ZIP_NAME) // 1024} KB), skipping download.")

print(f"Extracting to {EXTRACT_DIR}/ ...")
os.makedirs(EXTRACT_DIR, exist_ok=True)
with zipfile.ZipFile(ZIP_NAME, "r") as zf:
    zf.extractall(EXTRACT_DIR)

images_dir = os.path.join(EXTRACT_DIR, "Kvasir-SEG", "images")
masks_dir = os.path.join(EXTRACT_DIR, "Kvasir-SEG", "masks")
if os.path.isdir(images_dir) and os.path.isdir(masks_dir):
    print(f"Images: {len(os.listdir(images_dir))} files")
    print(f"Masks:  {len(os.listdir(masks_dir))} files")
else:
    found = os.listdir(EXTRACT_DIR)
    print(f"Content in {EXTRACT_DIR}: {found}")
    if found:
        rec = os.path.join(EXTRACT_DIR, found[0])
        print(f"  Sub-content: {os.listdir(rec)[:10]}...")
print("Done!")