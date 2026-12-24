"""Restore the original full-volume observations from saved frame caches."""

from pathlib import Path
import json
import re
import numpy as np
import torch

TRAINING_STD = np.array(
    [0.5500733369363173, 0.496582933582666, 0.5548379299982122], dtype=np.float64
)
SCALE = float(np.sqrt(np.mean(TRAINING_STD**2)))
NOMINAL_DT = 0.071960


class Cases:
    def __init__(
        self, root, resolution, protocol, observations=None, observation_protocol=None
    ):
        self.root, self.resolution, self.protocol = Path(root), resolution, protocol
        if resolution == 128:
            self.ids = np.asarray(protocol["frame_ids"], dtype=np.int64)
            self.times = np.load(self.root / "frame_times.npy", allow_pickle=False)
            self.seeds = np.repeat(
                protocol["test_seeds_in_archive_order"], protocol["windows_per_seed"]
            )
        else:
            path = (
                Path(observations)
                if observations
                else self.root / "test_observations.npz"
            )
            with np.load(path, allow_pickle=False) as z:
                self.ids = z["frame_ids"].copy()
                self.offsets = z["time_offsets_from_t0"].copy()
                self.planes = z["noisy_planes"].copy()
                self.seeds = z["trajectory_seed"].copy()
            if observation_protocol is None:
                raise ValueError(
                    "64-cubed replay needs --observation-protocol (original plane indices/noise settings)"
                )
            config = json.loads(Path(observation_protocol).read_text())
            self.obs = config.get("observation", config)
            for key in ["plane_indices", "noise_seed", "noise_std_by_component"]:
                if key not in self.obs:
                    raise ValueError("Missing observation setting: " + key)
            archived = protocol.get("observation", {})
            for key in ["noise_seed", "noise_std_by_component"]:
                # Noise is applied in float32; JSON may retain the original
                # float64 calibration or its float32 representation.
                dtype = np.float32 if key == "noise_std_by_component" else np.int64
                if key in archived and not np.array_equal(
                    np.asarray(archived[key], dtype=dtype),
                    np.asarray(self.obs[key], dtype=dtype),
                ):
                    raise ValueError("Observation protocols differ: " + key)
            self.paths = {}
            for p in self.root.rglob("*.npy"):
                match = re.search(r"(\d+)$", p.stem)
                if not match:
                    continue
                shape = np.load(p, mmap_mode="r", allow_pickle=False).shape
                if shape == (3, 64, 64, 64):
                    frame = int(match.group(1))
                    if frame in self.paths:
                        raise ValueError("Duplicate cached frame " + str(frame))
                    self.paths[frame] = p
            expected = np.array(
                [
                    v
                    for seed in protocol["test_seeds"]
                    for v in protocol["test_windows"][str(seed)]
                ]
            )
            np.testing.assert_array_equal(self.ids, expected)
        if self.ids.shape != (138, 3):
            raise ValueError("Expected the frozen 138-window test protocol")

    def frame(self, idx):
        p = (
            self.root / "test_velocity" / f"{int(idx):05d}.npy"
            if self.resolution == 128
            else self.paths[int(idx)]
        )
        a = np.load(p, allow_pickle=False)
        if (
            a.shape != (3, self.resolution, self.resolution, self.resolution)
            or a.dtype != np.float32
            or not np.isfinite(a).all()
        ):
            raise ValueError("Invalid cached frame: " + str(p))
        return a

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        i0, i1, _ = map(int, self.ids[index])
        truth = self.frame(i0)
        later = self.frame(i1)
        if self.resolution == 128:
            rng = np.random.default_rng(np.random.SeedSequence([128707, i1]))
            noise = (
                rng.standard_normal(later.shape, dtype=np.float32)
                * (0.05 * TRAINING_STD).astype(np.float32)[:, None, None, None]
            )
            observed = (later + noise) / SCALE
            ts = self.times[self.ids[index]]
            lags = (ts[1:] - ts[0]) / NOMINAL_DT - [1.0, 2.0]
        else:
            rng = np.random.Generator(
                np.random.PCG64(
                    np.random.SeedSequence([int(self.obs["noise_seed"]), i1, 1])
                )
            )
            noise = rng.standard_normal(later.shape, dtype=np.float32)
            # Match the original tensor arithmetic and saved pilot-plane replacement.
            observed = torch.from_numpy(later) / SCALE
            observed = observed + torch.from_numpy(noise) * (
                observed.new_tensor(
                    self.obs["noise_std_by_component"], dtype=torch.float32
                ).reshape(3, 1, 1, 1)
                / SCALE
            )
            observed.index_copy_(
                1,
                torch.tensor(
                    self.obs["plane_indices"], dtype=torch.long, device=observed.device
                ),
                torch.from_numpy(self.planes[index]) / SCALE,
            )
            observed = observed.numpy()
            lags = self.offsets[index] / NOMINAL_DT - [1.0, 2.0]
        return tuple(
            torch.from_numpy(np.asarray(a, dtype=np.float32)).unsqueeze(0)
            for a in [truth / SCALE, lags, observed]
        )
