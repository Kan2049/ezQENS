"""Regenerate the two synthetic Barnes jump-rotation examples."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import numpy.typing as npt
from scipy.special import voigt_profile  # type: ignore[import-untyped]

ROOT = Path(__file__).resolve().parent
Q = np.arange(1, 21, dtype=np.float64) / 5
ENERGY = np.arange(-500, 501, dtype=np.float64) / 50
DISTANCE = 2.0
SIGMA_R = 0.1 / np.sqrt(8 * np.log(2))
SAMPLE_COUNTS = 375_000
RESOLUTION_COUNTS = 3_750_000
SEED = 94238

FloatArray = npt.NDArray[np.float64]


def weights(sites: int, q: FloatArray) -> tuple[FloatArray, ...]:
    """Elastic and ordered (narrow, broad if present) integrated weights."""
    j = np.sinc(q * DISTANCE / np.pi)
    if sites == 3:
        return (1 + 2 * j) / 3, 2 * (1 - j) / 3
    j_diagonal = np.sinc(np.sqrt(2) * q * DISTANCE / np.pi)
    return (
        (1 + 2 * j + j_diagonal) / 4,
        (1 - j_diagonal) / 2,
        (1 - 2 * j + j_diagonal) / 4,
    )


def write_spectra(
    path: Path, counts: npt.NDArray[np.int64], expected: FloatArray
) -> None:
    sigma = np.sqrt(np.maximum(np.broadcast_to(expected, counts.shape), 1.0))
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(
            "#DAVE ASCII OUTPUT\n"
            "#X Units: Energy / meV\n"
            "#Y Units: I (arbitrary units)\n"
            "#Group Label: Q\n"
            "#Group Units: wavevector:A-1\n"
            "#Number of Groups: 20\n"
            "#Begin\n"
        )
        for index, (q, row, errors) in enumerate(zip(Q, counts, sigma, strict=True), 1):
            stream.write(
                f"#Group Number: {index}\n#Group Value: {q:.1f}\n"
                "#X Value Intensity dIntensity\n"
            )
            for energy, count, error in zip(ENERGY, row, errors, strict=True):
                stream.write(f"{energy:.2f} {count} {float(error)!r}\n")


def generate(
    root: Path,
    *,
    sample_counts: int = SAMPLE_COUNTS,
    resolution_counts: int = RESOLUTION_COUNTS,
    seed: int = SEED,
) -> None:
    gaussian = np.exp(-0.5 * (ENERGY / SIGMA_R) ** 2) / (SIGMA_R * np.sqrt(2 * np.pi))
    profiles = (gaussian, *(voigt_profile(ENERGY, SIGMA_R, w / 2) for w in (1, 2)))
    for sites in (3, 4):
        rng = np.random.default_rng(seed + sites)
        destination = root / f"c{sites}"
        destination.mkdir(parents=True, exist_ok=True)
        fractions = weights(sites, Q)
        sample = np.sum(
            [
                f[:, None] * p
                for f, p in zip(fractions, profiles[: sites - 1], strict=True)
            ],
            axis=0,
        )
        sample *= sample_counts / sample.sum(axis=1, keepdims=True)
        resolution = resolution_counts * gaussian / gaussian.sum()
        write_spectra(destination / "sample.dat", rng.poisson(sample), sample)
        write_spectra(
            destination / "resolution.dat",
            rng.poisson(resolution, size=sample.shape),
            resolution,
        )
        table = (
            "Q (1/angstrom)\tQ lower (1/angstrom)\tQ upper (1/angstrom)\tEISF\t"
            "L1 weight\tL1 FWHM (meV)"
            + ("\tL2 weight\tL2 FWHM (meV)" if sites == 4 else "")
        )
        rows = [table]
        for index, q in enumerate(Q):
            row = f"{q:.1f}\t{q - 0.1:.1f}\t{q + 0.1:.1f}\t"
            row += f"{fractions[0][index]:.16g}\t{fractions[1][index]:.16g}\t1"
            if sites == 4:
                row += f"\t{fractions[2][index]:.16g}\t2"
            rows.append(row)
        (destination / "expected.tsv").write_text(
            "\n".join(rows) + "\n", encoding="utf-8", newline="\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    generate(args.output)
