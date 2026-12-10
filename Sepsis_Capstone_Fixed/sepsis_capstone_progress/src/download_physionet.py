"""Download the official PhysioNet/CinC 2019 training sets A and B.
Run: python src/download_physionet.py --output data/physionet2019
The source is public under CC BY 4.0. Keep the source attribution with the data.
"""
from pathlib import Path
import argparse, urllib.request, zipfile

BASE = "https://physionet.org/files/challenge-2019/1.0.0/"
FILES = ["training_setA.zip", "training_setB.zip"]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', default='data/physionet2019')
    args = p.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = out / name
        if not target.exists() or target.stat().st_size == 0:
            url = BASE + name
            print(f'Downloading {url}')
            urllib.request.urlretrieve(url, target)
        print(f'Extracting {target.name}')
        with zipfile.ZipFile(target) as z:
            z.extractall(out / name.replace('.zip', ''))
    print('Done. Check the extracted folders before running analysis.')

if __name__ == '__main__': main()
