# DelHDC-CF

Cancelable fingerprint templates built from Delaunay triangulation of the
minutiae set and hyperdimensional computing.

The minutiae are triangulated, each triangle is read from its three vertex
perspectives, and each perspective yields a canonical five-element tuple of
two edge lengths, two radial orientations and the internal angle. Every
element is mapped through an interpolated continuous item memory seeded by
the user's key, the five hypervectors are bound by element-wise product, and
all perspectives are bundled by majority vote into one binary template.

Because the item memory is generated from the user's key, reissuing the key
reissues the entire vector space: the old template becomes unlinkable to the
new one, which is what makes the scheme cancelable.

## Layout

```
models/
  hdc_encoder.py    item memory, soft quantization, binding, bundling
utils/
  dataset.py        FVC minutiae files and comparison pairs
  geometry.py       Delaunay triangulation and canonical tuple extraction
  metrics.py        Hamming distance and equal error rate
evaluate.py         entry point
requirements.txt
```

DelHDC-CF is not a learned scheme, so there is no training stage and no
`train.py`; `evaluate.py` is the only entry point.

## Install

```
pip install -r requirements.txt
```

## Data

FVC2002 is **not redistributable** — request it from the official site and
point `--dataset` at an extracted database directory. The directory must
hold one minutiae file per impression, named `<finger>_<impression>.tif.txt`,
whitespace separated, one minutia per line:

```
x  y  theta(radians)  [type]
```

The minutiae themselves come from a separate extractor; this repository
does not include one.

## Run

```
python evaluate.py --dataset /path/to/FVC2002/DB2_a
python evaluate.py --dataset /path/to/FVC2002/DB2_a --genuine-protocol first-two
python evaluate.py --dataset /path/to/FVC2002/DB2_a --dim 10000 --bins 11 --json results.json
```

Defaults are D = 10,000 and N = 11.

## Scenarios

| scenario | same finger | same key |
| --- | --- | --- |
| Genuine match | yes | yes |
| Stolen-key attack | no | yes |
| Revocability check | yes | no |
| Zero-effort impostor | no | no |

EER is reported under the stolen-key condition, that is, against impostors
who hold the victim's key.

## Genuine protocol

`--genuine-protocol` selects which impression pairs count as genuine
comparisons, and it changes the reported figures substantially:

| protocol | genuine pairs | |
| --- | --- | --- |
| `all-pairs` (default) | 2,800 | every within-finger impression pair; the FVC2002 standard |
| `first-two` | 100 | impression 1 vs 2 only |

The impostor set is the same either way: the first impression of every
finger against the first impression of every other finger, 4,950 pairs.
State which protocol you used when quoting any figure from this code.
