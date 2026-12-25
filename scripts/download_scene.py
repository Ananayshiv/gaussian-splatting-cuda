"""Download one scene of the Mip-NeRF 360 dataset: photos plus COLMAP's camera poses.

    python scripts/download_scene.py garden

The official archive is 12 GB. Only the parts of the chosen scene are fetched, with HTTP range requests.
Please check the dataset's terms at https://jonbarron.info/mipnerf360/ before using it for anything but research.
"""

import argparse
import io
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://storage.googleapis.com/gresearch/refraw360/360_v2.zip"


class RemoteFile(io.RawIOBase):
    """A read-only, seekable file on a web server."""

    def __init__(self, url):
        self.url, self.at = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as reply:
            self.size = int(reply.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def readinto(self, buffer):
        end = min(self.at + len(buffer), self.size)
        if end <= self.at:
            return 0
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.at}-{end - 1}"})
        with urllib.request.urlopen(request, timeout=60) as reply:
            data = reply.read()
        buffer[: len(data)] = data
        self.at += len(data)
        return len(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", choices=["bicycle", "bonsai", "counter", "garden", "kitchen", "room", "stump"])
    ap.add_argument(
        "--images", default="images_4", choices=["images_2", "images_4", "images_8"], help="photo size: 1/2, 1/4 or 1/8"
    )
    ap.add_argument("--out", type=Path, default=Path("data"))
    args = ap.parse_args()

    def archive():
        return zipfile.ZipFile(io.BufferedReader(RemoteFile(URL), 1 << 20))

    wanted = (f"{args.scene}/{args.images}/", f"{args.scene}/sparse/0/")
    names = [i.filename for i in archive().infolist() if i.filename.startswith(wanted) and not i.is_dir()]
    names = [n for n in names if not (args.out / n).exists()]

    def fetch(some):
        with archive() as z:  # one connection per worker
            for name in some:
                target = args.out / name
                target.parent.mkdir(parents=True, exist_ok=True)
                part = target.with_suffix(".part")
                part.write_bytes(z.read(name))  # zipfile checks the checksum
                part.rename(target)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, [names[i::8] for i in range(8)]))
    print(f"{args.out / args.scene}: {len(names)} new files")


if __name__ == "__main__":
    main()
