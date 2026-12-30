"""Recalculate aggregate results without recordings or individual ratings (Python 3.10+)."""
from fractions import Fraction
from statistics import mean

# Table 2. Each tuple contains the sums of three ratings in A/B/C and
# the single Qwen2-Audio rating in A/B/C. No listener IDs or responses.
CELLS = {
    "S01-T1": ((11, 12, 13), (5, 5, 5)),
    "S01-T2": ((16, 18, 17), (5, 5, 5)),
    "S01-T3": ((13, 11, 14), (5, 5, 5)),
    "S01-T4": ((19, 20, 19), (5, 7, 7)),
    "S02-T1": ((14,  9, 11), (5, 5, 5)),
    "S02-T2": ((20, 19, 19), (5, 5, 5)),
    "S02-T3": ((14, 11, 13), (5, 5, 5)),
    "S02-T4": ((20, 18, 17), (5, 5, 5)),
}


def contrasts(row):
    a, b, c = row
    return b - a, b - c


def vectors(items):
    for key in items:
        sums, model = CELLS[key]
        yield tuple(Fraction(x, 3) for x in sums), model


def fmt(xs):
    return "  ".join(f"{float(x):.6f}" for x in xs)


def summary(keys):
    for label, rows in zip(("listeners", "model"), zip(*vectors(keys))):
        means = tuple(map(mean, zip(*rows)))
        print(label, fmt(means + contrasts(means)))


def errors(keys, constant=None):
    """Mean absolute distances for levels and the two shifts, respectively."""
    rows = []
    for listeners, model in vectors(keys):
        prediction = model if constant is None else (constant,) * 3
        delta = tuple(x - y for x, y in zip(prediction, listeners))
        rows.append((mean(map(abs, delta)), *map(abs, contrasts(delta))))
    return tuple(map(mean, zip(*rows)))


def main():
    print("Item means: listener A B C | model A B C")
    for key, (human, model) in zip(CELLS, vectors(CELLS)):
        print(key, fmt(human), "|", fmt(model))
    for name, keys in [
        ("All", list(CELLS)),
        ("S01", [k for k in CELLS if k.startswith("S01")]),
        ("S02", [k for k in CELLS if k.startswith("S02")]),
        ("First targets", [k for k in CELLS if k.endswith("T1")]),
    ]:
        print(name, "A B C B-A B-C")
        summary(keys)
    for omit in (None, "S01-T4"):
        keys = [k for k in CELLS if k != omit]
        print("Post hoc MAE: ratings B-A B-C | omitted:", omit)
        print("Qwen", fmt(errors(keys)))
        print("Fixed 5", fmt(errors(keys, 5)))
        assert all(errors(keys, k)[1:] == errors(keys, 5)[1:] for k in range(1, 8))
    assert errors(CELLS) == (Fraction(35, 36), Fraction(7, 8), Fraction(11, 24))
    assert errors(CELLS, 5) == (Fraction(19, 18), Fraction(17, 24), Fraction(11, 24))
    assert errors(keys) == errors(keys, 5)


if __name__ == "__main__":
    main()
