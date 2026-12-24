"""Cache only the frozen protocol's frames at 64³ or 128³."""

import argparse, json
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resolution", type=int, choices=[64, 128], required=True)
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--source",
        help="Local Zarr group; otherwise use the protocol-pinned Hugging Face dataset",
    )
    p.add_argument(
        "--revision",
        help="Exact dataset commit, required if the protocol has no pinned revision",
    )
    a = p.parse_args()
    from scipy.signal import resample
    import zarr

    protocol = json.loads(a.protocol.read_text())
    revision = protocol.get("dataset_revision") or a.revision
    if (
        protocol.get("dataset_revision")
        and a.revision
        and a.revision != protocol["dataset_revision"]
    ):
        p.error("Revision differs from frozen protocol")
    if not a.source and not revision:
        p.error(
            "Supply the original --revision; no floating main-branch download is used"
        )
    repo = "ydai17/TIDE-decay_saffman_v2"
    source = a.source or f"https://huggingface.co/datasets/{repo}/resolve/{revision}"
    group = zarr.open_group(source, mode="r")
    velocity = group["u"]
    ids = np.asarray(
        protocol["frame_ids"]
        if a.resolution == 128
        else [
            w
            for seed in protocol["test_seeds"]
            for w in protocol["test_windows"][str(seed)]
        ],
        dtype=np.int64,
    )
    if ids.shape != (138, 3):
        raise ValueError("Expected 138 frozen triplets")
    if tuple(velocity.shape) != (400, 3, 256, 256, 256):
        raise ValueError("Dataset shape differs from original source")
    cache = a.output_dir / ("test_velocity" if a.resolution == 128 else "velocity")
    cache.mkdir(parents=True, exist_ok=True)
    for k, frame in enumerate(np.unique(ids)):
        path = cache / f"{int(frame):05d}.npy"
        if path.exists():
            existing = np.load(path, mmap_mode="r", allow_pickle=False)
            if (
                existing.shape != (3, a.resolution, a.resolution, a.resolution)
                or existing.dtype != np.float32
            ):
                raise ValueError("Invalid existing cache " + str(path))
            continue
        field = np.asarray(velocity[int(frame)], dtype=np.float32)
        for axis in [1, 2, 3]:
            field = resample(field, a.resolution, axis=axis)
        field = np.ascontiguousarray(field, dtype=np.float32)
        if not np.isfinite(field).all():
            raise ValueError("Nonfinite downloaded frame")
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as h:
            np.save(h, field, allow_pickle=False)
        temporary.replace(path)
        print(f"{k + 1}/{len(np.unique(ids))} frames", flush=True)
    np.save(
        a.output_dir / "frame_times.npy", np.asarray(group["t"][:]), allow_pickle=False
    )
    (a.output_dir / "cache_source.json").write_text(
        json.dumps(
            dict(
                dataset=repo,
                revision=revision,
                source=source,
                resolution=a.resolution,
                frame_ids=np.unique(ids).tolist(),
                resampling="scipy.signal.resample, axes 1/2/3, float32",
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
