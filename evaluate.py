#!/usr/bin/env python3
"""DelHDC-CF: evaluate cancelable fingerprint templates on an FVC database.

Reports the mean fractional Hamming distance for the four security
scenarios, and the EER and operating threshold under the stolen-key
condition.

    python evaluate.py --dataset /path/to/FVC2002/DB2_a
    python evaluate.py --dataset ... --genuine-protocol first-two
    python evaluate.py --dataset ... --dim 10000 --bins 11 --json results.json

DelHDC-CF is not a learned scheme, so there is no training stage; this is
the only entry point.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys

import numpy as np

from models import HDCEncoder, generate_item_memory
from utils import FVCDataset, equal_error_rate, extract_tuples, hamming


def build_templates(ds: FVCDataset, enc: HDCEncoder, mems: np.ndarray,
                    impressions=None) -> tuple[dict, list]:
    """Encode every requested impression under one item memory."""
    out, skipped = {}, []
    for f in ds.fingers:
        for i in (impressions or ds.impressions):
            try:
                tuples, _ = extract_tuples(ds.minutiae(f, i))
                out[(f, i)] = enc.encode(tuples, mems)
            except (OSError, ValueError) as exc:
                skipped.append((f, i, str(exc)))
    return out, skipped


def distances(tpl: dict, pairs) -> np.ndarray:
    return np.array([hamming(tpl[a], tpl[b]) for a, b in pairs
                     if a in tpl and b in tpl])


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True,
                    help="directory of <finger>_<impression>.tif.txt minutiae files")
    ap.add_argument("--dim", type=int, default=10000, help="hypervector dimension D")
    ap.add_argument("--bins", type=int, default=11, help="quantization bins N")
    ap.add_argument("--fingers", type=int, default=100)
    ap.add_argument("--impressions", type=int, default=8)
    ap.add_argument("--genuine-protocol", choices=("all-pairs", "first-two"),
                    default="all-pairs",
                    help="all-pairs: every within-finger impression pair (FVC "
                         "standard, 2,800). first-two: impression 1 vs 2 only (100)")
    ap.add_argument("--shared-key", type=int, default=101,
                    help="key every identity shares under the stolen-key condition")
    ap.add_argument("--revoked-key", type=int, default=999,
                    help="reissued key used for the revocability test")
    ap.add_argument("--json", help="also write the results to this JSON file")
    args = ap.parse_args()

    ds = FVCDataset(args.dataset, args.fingers, args.impressions)
    enc = HDCEncoder(args.dim, args.bins)
    D_ = args.dim

    # Stolen-key condition: every identity encoded under ONE shared key.
    shared = generate_item_memory(args.shared_key, D_, args.bins)
    tpl, skipped = build_templates(ds, enc, shared)
    print(f"encoded {len(tpl)} templates under the shared key"
          f"{f', skipped {len(skipped)}' if skipped else ''}", file=sys.stderr)

    genuine = distances(tpl, ds.genuine_pairs(args.genuine_protocol))
    stolen = distances(tpl, ds.impostor_pairs())

    # Per-identity keys: zero-effort impostors hold a key of their own.
    own = {}
    for f in ds.fingers:
        if (f, 1) not in tpl:
            continue
        mems = generate_item_memory(f, D_, args.bins)
        own[(f, 1)] = enc.encode(extract_tuples(ds.minutiae(f, 1))[0], mems)
    zero_effort = distances(own, [((a, 1), (b, 1))
                                  for a, b in itertools.combinations(ds.fingers, 2)])

    # Revocability: same impression, reissued key.
    revoked_mems = generate_item_memory(args.revoked_key, D_, args.bins)
    revocability = np.array([
        hamming(tpl[(f, 1)], enc.encode(extract_tuples(ds.minutiae(f, 1))[0], revoked_mems))
        for f in ds.fingers if (f, 1) in tpl])

    eer, tau = equal_error_rate(genuine, stolen)

    rows = [("Genuine match", genuine), ("Stolen-key attack", stolen),
            ("Revocability check", revocability), ("Zero-effort impostor", zero_effort)]
    print(f"\nMean fractional Hamming distance (D = {D_:,}, N = {args.bins}, "
          f"genuine protocol = {args.genuine_protocol})")
    print(f"{'Scenario':<22}{'Distance (mu +/- sigma)':<26}{'Differing bits':>15}{'pairs':>9}")
    for name, arr in rows:
        print(f"{name:<22}{arr.mean():.4f} +/- {arr.std():.4f}{'':<8}"
              f"{round(arr.mean() * D_):>14,}{arr.size:>9,}")

    print("\nOperating point under the stolen-key condition")
    print(f"{'Equal error rate':<40}{eer * 100:.3f}%")
    print(f"{'Optimal threshold tau* (distance)':<40}{tau:.4f}")
    print(f"{'Threshold in bits':<40}{round(tau * D_):,}")

    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"dim": D_, "bins": args.bins,
                       "genuine_protocol": args.genuine_protocol,
                       "eer_percent": eer * 100, "tau": tau,
                       "tau_bits": round(tau * D_), "skipped": skipped,
                       "scenarios": {n: {"mean": float(a.mean()), "std": float(a.std()),
                                         "bits": round(float(a.mean()) * D_),
                                         "pairs": int(a.size)} for n, a in rows}},
                      fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
