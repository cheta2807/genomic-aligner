# GPU-Accelerated Genomic Sequence Aligner

A high-throughput DNA sequence alignment pipeline that runs the heavy work
(Smith-Waterman alignment) on the GPU, orchestrated from Python.
Built as part of the Zaalima Development Python internship (Project 2).

## Goals
- Read terabyte-scale FASTA/FASTQ files with chunked, memory-mapped I/O
- Pure-Python Smith-Waterman baseline as the accuracy reference
- GPU kernels (Numba `@cuda.jit` or PyCUDA) whose output matches the baseline exactly
- Multithreaded I/O overlapped with GPU execution
- Burrows-Wheeler index (Cython) to pre-filter candidate positions
- Rich/Textual terminal dashboard, VCF reports, and benchmarks against Bowtie2 and BWA

## Project structure
```
genomic-aligner/
├── python/
│   ├── ingest/      # FASTA/FASTQ readers, memory-mapped chunking
│   ├── baseline/    # pure-Python Smith-Waterman
│   ├── gpu/         # Numba/PyCUDA orchestration
│   ├── pipeline/    # threading, dashboard
│   └── vcf/         # variant reports
├── kernels/         # low-level C/CUDA/Cython code (separate branches)
├── tests/
├── scripts/         # helper scripts (read simulator)
├── data/            # raw/ and processed/ (large files are git-ignored)
├── benchmarks/
├── docs/
├── requirements.txt
└── README.md
```

## Getting started
```bash
git clone https://github.com/cheta2807/genomic-aligner.git
cd genomic-aligner
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
pytest                            # all tests should pass
```

### Prepare test data
```bash
# phiX174 genome (about 5 KB, good for quick tests)
curl -o data/raw/phix.fasta "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_001422.1&rettype=fasta&retmode=text"

# E. coli K-12 genome (about 4.6 MB, for larger tests)
curl -o data/raw/ecoli.fasta "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_000913.3&rettype=fasta&retmode=text"

# Simulate 5000 reads of length 100 with a 1% error rate
python scripts/simulate_reads.py data/raw/phix.fasta data/raw/reads.fastq --n 5000 --length 100
```

### Quick usage
```python
from ingest import iter_fasta, iter_fasta_chunks, parse_fasta_chunk, iter_fastq

for header, seq in iter_fasta("data/raw/phix.fasta"):
    print(header, len(seq))
```

## Team rules

### Branches
- `main`: stable, reviewed code only. Nobody pushes directly.
- `develop`: where finished features are combined and tested.
- Feature branches are created from `develop` and named `type/short-description`, for example `feature/fasta-reader`, `feature/cuda-kernel`, `fix/chunk-boundary-bug`.
- Python orchestration code goes in `python/`. Low-level C/CUDA/Cython code goes in `kernels/` and is committed on separate branches.

### Commit messages
Format: `type: short description in present tense`

| Type | Use for |
|---|---|
| `feat:` | a new feature |
| `fix:` | a bug fix |
| `test:` | adding or updating tests |
| `docs:` | documentation changes |
| `refactor:` | cleanup with no behaviour change |
| `chore:` | setup, dependencies, configuration |

Every team member commits **daily**, in small and meaningful commits.

### Pull requests and reviews
1. Open a pull request from your feature branch into `develop`.
2. Describe what changed and how you tested it.
3. At least one teammate must approve before merging.
4. Tests must pass, and GPU output must match the baseline results.
5. The author merges after approval and deletes the branch.
6. `develop` is merged into `main` only at the mid-project and final reviews.

### Do not
- Push directly to `main`.
- Commit large data files or secrets.

## Weekly plan
| Week | Focus |
|---|---|
| 1 | FASTA/FASTQ ingestion, pure-Python Smith-Waterman baseline, branch rules |
| 2 | GPU kernels, memory pooling and zero-copy transfers, accuracy tests |
| 3 | Multithreaded I/O, Burrows-Wheeler index in Cython, terminal dashboard |
| 4 | Benchmarks vs Bowtie2/BWA, VCF reports, final documentation |
