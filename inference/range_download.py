"""Resume approved public model files from their pinned revision in parallel ranges."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import time

import requests
from urllib3.exceptions import HTTPError


def fetch_range(url, path, lo, hi, total):
    for attempt in range(4):
        offset = path.stat().st_size if path.exists() else 0
        if offset == hi-lo+1:
            return path
        start = lo + offset
        try:
            with requests.get(url, headers={"Range": f"bytes={start}-{hi}", "Accept-Encoding": "identity"}, stream=True,
                              timeout=(12, 42)) as response:
                expected = f"bytes {start}-{hi}/{total}"
                if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError(f"Range {response.status_code} {response.headers.get('Content-Range')}")
                with path.open("ab") as f:
                    for piece in response.raw.stream(2**20, decode_content=False):
                        f.write(piece)
            if path.stat().st_size == hi-lo+1:
                return path
        except (requests.RequestException, HTTPError, OSError, ValueError) as error:
            print("range retry", path, attempt+1, str(error), flush=True)
        time.sleep(2 + attempt)
    raise RuntimeError(f"Range incomplete {path}")


def fetch_models(repo, revision, target, files, workers):
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    from huggingface_hub._local_folder import get_local_download_paths

    def submit(file, pool):
        name, length = file.rfilename, file.size
        path = target / name
        if path.exists() and path.stat().st_size == length:
            return None
        url = hf_hub_url(repo, name, revision=revision, endpoint="https://hf-mirror.com")
        metadata = get_hf_file_metadata(url, timeout=15)
        assert metadata.commit_hash == revision and metadata.size == length, (repo, name)
        prefix = get_local_download_paths(target, name).incomplete_path(metadata.etag)
        start = prefix.stat().st_size if prefix.exists() else 0
        assert start <= length
        ranges = target / ".ranges" / name / str(start)
        ranges.mkdir(parents=True, exist_ok=True)
        width = min(320*2**20, max(64*2**20, (length-start+workers-1)//workers))
        futures = [pool.submit(fetch_range, url, ranges / f"{i}.part", i, min(i+width, length)-1, length)
                   for i in range(start, length, width)]
        print(repo, name, "reused", start, "total", length, "ranges", len(futures), flush=True)
        return path, length, prefix, futures

    pending = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for file in files:
            job = submit(file, pool)
            if job is not None:
                pending.append(job)
        for path, length, prefix, futures in pending:
            pieces = [future.result() for future in futures]
            temporary = path.with_suffix(path.suffix + ".assembly")
            with temporary.open("wb") as target_file:
                for part in ([prefix] if prefix.exists() else []) + pieces:
                    with part.open("rb") as chunk:
                        shutil.copyfileobj(chunk, target_file, 4*2**20)
            assert temporary.stat().st_size == length, path
            temporary.replace(path)
            for part in pieces:
                part.unlink()
            prefix.unlink(missing_ok=True)
            print(repo, path.name, "ready", length, flush=True)
