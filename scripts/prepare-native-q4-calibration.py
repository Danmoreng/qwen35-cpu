#!/usr/bin/env python3
"""Prepare the covariance and importance inputs for the 0.8B Native Q4 pack."""
import argparse
import json
from pathlib import Path
import runpy
import shutil
import struct
import tempfile

import numpy as np

from evaluation_common import sha


HEADER = struct.Struct("<8sQQIQ")
HEAD = "model.language_model.embed_tokens.weight"
BLOCK = 128
BODY_DAMPING = 0.03
HEAD_DAMPING = 0.003


def read_stats(path, magic, values_per_channel):
    with path.open("rb") as stream:
        header = stream.read(HEADER.size)
        kind, columns, seed, basis, samples = HEADER.unpack(header)
        if kind != magic or columns == 0 or columns % BLOCK or not samples:
            raise ValueError(f"Invalid statistics header in {path}")
        values = np.fromfile(stream, dtype="<f4")
    if path.stat().st_size != HEADER.size + values.nbytes:
        raise ValueError(f"Invalid statistics length in {path}")
    if values.size != columns * values_per_channel or not np.isfinite(values).all():
        raise ValueError(f"Invalid statistics for {columns} columns in {path}")
    return header, (columns, seed, basis, samples), values


def upper_inverse_factor(moment, damping):
    inverse = np.linalg.inv(moment.astype(np.float64) + damping * np.eye(BLOCK))
    return np.linalg.cholesky(0.5 * (inverse + inverse.swapaxes(-1, -2))).swapaxes(-1, -2)


def prepare(importance, covariance, output):
    importance_manifest = json.loads((importance / "manifest.json").read_text())
    covariance_manifest = json.loads((covariance / "manifest.json").read_text())
    if importance_manifest.get("version") != 1 or covariance_manifest.get("version") != 1:
        raise ValueError("Expected version 1 fitting manifests")
    if importance_manifest["docs"] != covariance_manifest["docs"]:
        raise ValueError("Fitting manifests have different document counts")
    importance_paths = {path.stem: path for path in importance.glob("*.cal")}
    covariance_paths = {path.stem: path for path in covariance.glob("*.cov")}
    if importance_paths.keys() != covariance_paths.keys() or HEAD not in importance_paths:
        raise ValueError("Expected matching importance and covariance tensors including the tied head")

    basis = runpy.run_path(str(Path(__file__).with_name("fit-dot4-quant.py")))
    seed = basis["SEED"]
    hadamard = np.ones((1, 1))
    while len(hadamard) < BLOCK:
        hadamard = np.block([[hadamard, hadamard], [hadamard, -hadamard]])
    hadamard /= np.sqrt(BLOCK)

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as tmp:
        pending = Path(tmp) / "stats"
        for kind in ("importance", "covariance"):
            (pending / kind).mkdir(parents=True)

        for name, cov_path in sorted(covariance_paths.items()):
            cal_path = importance_paths[name]
            cal_output = pending / "importance" / cal_path.name
            cov_output = pending / "covariance" / cov_path.name
            cov_header, (columns, cov_seed, cov_basis, samples), values = read_stats(
                cov_path, b"Q35COV1\0", 2 * BLOCK
            )
            data = values.reshape(-1, 2, BLOCK, BLOCK)
            moment = data[:, 0]
            if not np.array_equal(moment, moment.swapaxes(-1, -2)):
                raise ValueError(f"Asymmetric block second moments in {cov_path}")

            if name == HEAD:
                _, (cal_columns, cal_seed, cal_basis, cal_count), diagonal = read_stats(
                    cal_path, b"Q35CAL1\0", 1
                )
                if columns != cal_columns or any((cal_seed, cal_basis, cov_seed, cov_basis)):
                    raise ValueError("The source head statistics must share the identity basis")
                transform = basis["signs"](columns, seed).reshape(-1, BLOCK, 1) * hadamard
                rotated = transform.swapaxes(-1, -2) @ moment.astype(np.float64) @ transform
                rotated = 0.5 * (rotated + rotated.swapaxes(-1, -2))
                rotated_diagonal = np.diagonal(rotated, axis1=1, axis2=2)
                block_means = diagonal.reshape(-1, BLOCK).mean(axis=1, keepdims=True)
                head_importance = (np.maximum(rotated_diagonal, 0) * block_means).astype("<f4")
                cal_output.write_bytes(
                    HEADER.pack(b"Q35CAL1\0", columns, seed, 1, cal_count) + head_importance.tobytes()
                )
                moment[:] = rotated
                cov_header = HEADER.pack(b"Q35COV1\0", columns, seed, 1, samples)
                damping = HEAD_DAMPING
            else:
                shutil.copyfile(cal_path, cal_output)
                damping = BODY_DAMPING

            data[:, 1] = upper_inverse_factor(moment, damping)
            with cov_output.open("wb") as stream:
                stream.write(cov_header)
                data.tofile(stream)

        for kind, source, manifest in (
            ("importance", importance, importance_manifest),
            ("covariance", covariance, covariance_manifest),
        ):
            manifest.pop("tensors", None)
            manifest.update(
                head_basis="h128", head_sign_seed=seed,
                parent_manifest_sha256=sha(source / "manifest.json"),
            )
            if kind == "covariance":
                manifest.update(parent_damping=manifest["damping"], damping=BODY_DAMPING,
                                head_damping=HEAD_DAMPING)
            (pending / kind / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        pending.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--importance", type=Path, required=True)
    parser.add_argument("--covariance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.importance, args.covariance, args.output)


if __name__ == "__main__":
    main()
