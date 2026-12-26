"""下载 CIFAR-100-C 并跑通域偏移诊断链路。

curl 的 --retry 在 range 模式下会截断已有输出重新开始，进度会反复归零；
这里用 urllib 自己记录已写入字节数，从断点续传。原生 tar 也换成 tarfile，
避免中文路径经 PowerShell 传给外部程序时被转码。

用法：
    python fetch_cifar100c.py            # 下载 + 解压 + 转 parquet + 诊断
    python fetch_cifar100c.py --skip-download   # 只跑后半段
"""

import argparse
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# 本机到 Zenodo 的 IPv6 路由不可用，getaddrinfo 若优先返回 v6 地址会一直超时；
# 这里强制只解析 IPv4，避免每个分片都卡在不可达的 v6 连接上。
_orig_getaddrinfo = socket.getaddrinfo


def _ipv4_only(host, port, family=0, type=0, proto=0, flags=0):
    return _orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)


socket.getaddrinfo = _ipv4_only

REPO = Path(__file__).resolve().parent.parent
RAW = REPO / "data" / "cifar100_c_raw"
STAGE = Path(tempfile.gettempdir()) / "cifar100c_parts"
URL = "https://zenodo.org/records/3555552/files/CIFAR-100-C.tar"
SIZE = 2918473216
PARTS = 8


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fetch_part(i):
    chunk = SIZE // PARTS
    start = i * chunk
    end = SIZE - 1 if i == PARTS - 1 else (i + 1) * chunk - 1
    want = end - start + 1
    path = STAGE / f"part_{i:02d}"
    for attempt in range(200):
        have = path.stat().st_size if path.exists() else 0
        if have >= want:
            return i, want
        if have > want:
            path.unlink()
            have = 0
        req = urllib.request.Request(URL, headers={"Range": f"bytes={start + have}-{end}"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                if resp.status != 206:
                    raise RuntimeError(f"status={resp.status}, expected 206")
                with path.open("ab") as fh:
                    while True:
                        block = resp.read(1 << 20)
                        if not block:
                            break
                        fh.write(block)
        except Exception as exc:  # 网络抖动，续传重试
            log(f"part {i:02d} attempt {attempt + 1} error: {type(exc).__name__}: {exc}")
            time.sleep(3)
    raise RuntimeError(f"part {i} exhausted retries")


def download():
    STAGE.mkdir(parents=True, exist_ok=True)
    log(f"downloading {SIZE:,} bytes in {PARTS} parts -> {STAGE}")
    with ThreadPoolExecutor(max_workers=PARTS) as pool:
        futures = [pool.submit(fetch_part, i) for i in range(PARTS)]
        while any(not f.done() for f in futures):
            done = sum(p.stat().st_size for p in STAGE.glob("part_*") if p.stat().st_size)
            log(f"progress {done / 2**20:,.0f} MiB / {SIZE / 2**20:,.0f} MiB ({100 * done / SIZE:.1f}%)")
            time.sleep(30)
        for f in futures:
            f.result()

    total = sum((STAGE / f"part_{i:02d}").stat().st_size for i in range(PARTS))
    if total != SIZE:
        raise RuntimeError(f"assembled size {total:,} != {SIZE:,}")

    dst = RAW / "CIFAR-100-C.tar"
    RAW.mkdir(parents=True, exist_ok=True)
    with dst.open("wb") as out:
        for i in range(PARTS):
            with (STAGE / f"part_{i:02d}").open("rb") as fh:
                shutil.copyfileobj(fh, out, 1 << 22)
    log(f"assembled {dst.stat().st_size:,} bytes -> {dst}")
    for f in STAGE.glob("part_*"):
        f.unlink()


def extract():
    tar_path = RAW / "CIFAR-100-C.tar"
    log("extracting")
    with tarfile.open(tar_path) as tf:
        members = [m for m in tf.getmembers() if m.name.startswith("CIFAR-100-C/")]
        tf.extractall(RAW, members=members)
    labels = RAW / "CIFAR-100-C" / "labels.npy"
    if not labels.exists():
        raise RuntimeError("labels.npy missing after extract")
    log(f"extracted {len(members)} members")


def run(cmd):
    log("run: " + " ".join(cmd))
    proc = subprocess.run(cmd, cwd=REPO)
    if proc.returncode != 0:
        raise SystemExit(f"failed ({proc.returncode}): {' '.join(cmd)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    py = str(REPO / ".venv" / "Scripts" / "python.exe")
    if not args.skip_download:
        download()
    if not (RAW / "CIFAR-100-C" / "labels.npy").exists():
        extract()
    run([py, "-u", "scripts/prepare_cifar100_c.py", "--severities", "5"])
    run([py, "-u", "scripts/domain_shift_diagnostic.py", "--severities", "5", "--limit", "0"])
    log("ALL DONE")


if __name__ == "__main__":
    sys.exit(main())
