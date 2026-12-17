"""Replay Pixel timings from the four raw invocation times in each ABBA/BAAB block."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median


def block_means(times, block, candidate_first):
    """Return (control, candidate) in ns, regardless of which module loaded first."""
    first, second, third, fourth = times
    if min(times) <= 0:
        raise ValueError("Expected four positive invocation times")
    outside = (first + fourth) / 2
    inside = (second + third) / 2
    # The first loaded module runs on the outside of odd blocks and inside even ones.
    a, b = (outside, inside) if block % 2 else (inside, outside)
    return (b, a) if candidate_first else (a, b)


def replay(path):
    pairs = defaultdict(list)
    with path.open(newline="") as stream:
        rows = csv.reader(stream)
        next(rows)  # column names
        for control, candidate, loaded_first, block, *times in rows:
            if loaded_first not in (control, candidate):
                raise ValueError(f"Unknown first model {loaded_first}")
            pair = block_means(list(map(int, times)), int(block), loaded_first == candidate)
            pairs[control, candidate].append(pair)
    return pairs


def summarize(pairs):
    control, candidate = zip(*pairs)
    changes = [100 * (b / a - 1) for a, b in pairs]
    return (median(control) / 1e6, median(candidate) / 1e6, median(changes),
            sum(change < 0 for change in changes))


if __name__ == "__main__":
    data = Path(__file__).resolve().parents[1] / "results/profiles/blocks.csv"
    print("Control        Candidate        Control ms    Test ms    Change     Test wins")
    for (a, b), pairs in replay(data).items():
        control, candidate, change, wins = summarize(pairs)
        print(f"{a:14} {b:15} {control:11.2f} {candidate:10.2f} {change:+9.2f}% {wins:5}/{len(pairs)}")
