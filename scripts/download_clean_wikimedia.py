"""Curate clean outdoor environment negative samples from Wikimedia Commons API.

Downloads Creative Commons-licensed photographs across 5 ground surface types
(pavements/sidewalks, asphalt/streets, grass/lawns, forest trails, footpaths)
and splits them 80/20 into dataset/train/clean and dataset/val/clean.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image

HEADERS = {
    "User-Agent": "TACO-Clean-Dataset/1.0 (academic environmental research)"
}

CATEGORIES = [
    "Category:Pavements",
    "Category:Sidewalks",
    "Category:Asphalt",
    "Category:Roads",
    "Category:Lawns",
    "Category:Grass",
    "Category:Forest trails",
    "Category:Parks",
    "Category:Paths",
]


def get_category_image_urls(category: str, max_images: int = 160):
    urls = []
    continue_params = {}
    while len(urls) < max_images:
        params = {
            "action": "query",
            "format": "json",
            "generator": "categorymembers",
            "gcmtitle": category,
            "gcmtype": "file",
            "gcmlimit": min(50, max_images - len(urls)),
            "prop": "imageinfo",
            "iiprop": "url",
        }
        params.update(continue_params)
        try:
            r = requests.get("https://commons.wikimedia.org/w/api.php", params=params, headers=HEADERS, timeout=10)
            if r.status_code != 200:
                break
            data = r.json()
            for page in data.get("query", {}).get("pages", {}).values():
                info = page.get("imageinfo", [])
                if info:
                    url = info[0].get("url", "")
                    if url.split("?")[0].lower().endswith((".jpg", ".jpeg", ".png")):
                        urls.append(url)
            if "continue" in data:
                continue_params = data["continue"]
            else:
                break
        except Exception as exc:
            print(f"Error querying {category}: {exc}")
            break
    return urls


def download_and_save(args):
    url, save_path, size = args
    if save_path.exists():
        return True
    try:
        r = requests.get(url, headers=HEADERS, timeout=12)
        if r.status_code == 200:
            img = Image.open(BytesIO(r.content)).convert("RGB")
            if img.width >= 200 and img.height >= 200:
                img.thumbnail((size, size))
                img.save(save_path, "JPEG", quality=88)
                return True
    except Exception:
        pass
    return False


def main():
    parser = argparse.ArgumentParser(description="Download Wikimedia Commons clean ground images.")
    parser.add_argument("--out-dir", type=Path, default=Path("dataset"), help="Output dataset root directory")
    parser.add_argument("--target", type=int, default=1218, help="Total number of clean images to download")
    parser.add_argument("--val-ratio", type=float, default=0.20, help="Validation split ratio")
    parser.add_argument("--max-size", type=int, default=800, help="Maximum image dimension")
    parser.add_argument("--workers", type=int, default=16, help="Concurrent download threads")
    args = parser.parse_args()

    train_dir = args.out_dir / "train" / "clean"
    val_dir = args.out_dir / "val" / "clean"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    all_urls = []
    for cat in CATEGORIES:
        urls = get_category_image_urls(cat, max_images=160)
        print(f"  {cat}: {len(urls)} candidate URLs")
        all_urls.extend(urls)
        time.sleep(0.3)

    all_urls = list(dict.fromkeys(all_urls))
    print(f"Total unique URLs collected: {len(all_urls)}")

    val_target = int(round(args.target * args.val_ratio))
    tasks = []
    for idx, url in enumerate(all_urls[: args.target + 200]):
        split_dir = val_dir if idx < val_target else train_dir
        save_path = split_dir / f"clean_{idx:04d}.jpg"
        tasks.append((url, save_path, args.max_size))

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(download_and_save, tasks))

    print(f"Downloaded {sum(results)} images into {args.out_dir}")


if __name__ == "__main__":
    main()
