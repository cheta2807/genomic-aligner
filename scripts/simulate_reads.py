"""Simulate FASTQ reads from a reference FASTA (no external tools needed).

Usage:
    python scripts/simulate_reads.py data/raw/phix.fasta data/raw/reads.fastq --n 5000 --length 100
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
from ingest import iter_fasta  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("reference")
    p.add_argument("output")
    p.add_argument("--n", type=int, default=5000, help="number of reads")
    p.add_argument("--length", type=int, default=100, help="read length")
    p.add_argument("--error", type=float, default=0.01, help="substitution rate")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    random.seed(a.seed)
    genome = next(iter_fasta(a.reference))[1]
    if len(genome) < a.length:
        sys.exit("Reference is shorter than the read length")

    with open(a.output, "w") as out:
        for i in range(a.n):
            start = random.randint(0, len(genome) - a.length)
            read = list(genome[start:start + a.length])
            for j in range(len(read)):
                if random.random() < a.error:
                    read[j] = random.choice([b for b in "ACGT" if b != read[j]])
            out.write(f"@read{i}_pos{start}\n{''.join(read)}\n+\n{'I' * a.length}\n")
    print(f"Wrote {a.n} reads to {a.output}")


if __name__ == "__main__":
    main()
