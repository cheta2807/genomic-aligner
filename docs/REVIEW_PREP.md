# Review Preparation (Zaalima schedule)

- **Week 1 & 2 reviews:** 28 December 2026 to 5 January 2027
- **Week 3 & 4 reviews + final review and submission:** 6 January to 18 January 2027
- Questions: mentor@zaalima.in

The company asks: tasks completed, source code organised, documentation ready, and every member ready to **explain the implementation**.

## Before your slot
- [ ] All pull requests reviewed and merged into `develop`; `develop` merged into `main` for the review
- [ ] `pytest` passes on every machine
- [ ] README is accurate (structure, setup, data commands)
- [ ] Each member has commits on many different days
- [ ] Evidence saved in `docs/` (GPU run screenshot, memory check output)

## Who explains what
| Member | Be ready to explain |
|---|---|
| Chetan | FASTA/FASTQ reader, memory-mapped chunking, memory check, repo and review rules |
| Revati | Smith-Waterman: scoring matrix, traceback, why the baseline is the accuracy reference, her tests |
| Akshat | CUDA kernel: one thread per alignment, rolling rows, pinned memory, buffer reuse, GPU vs baseline tests |
| Anithaa | BWT and FM-index: how backward search works and how seeds give candidate positions |

## Two-minute demo script
```
pytest
python scripts/memory_check.py --size-mb 600
python scripts/simulate_reads.py data/raw/phix.fasta data/raw/reads.fastq --n 5000 --length 100
```
Then show the GPU run output from Colab and the closed pull requests on GitHub.

## Questions to expect
1. Why local alignment (Smith-Waterman) and not global?
2. Why keep a slow pure-Python version? (It is the correctness reference for the GPU.)
3. How does your reader avoid loading a huge file into RAM?
4. What limits GPU speed? (Memory use per thread, PCIe transfers, the 256-base limit.)
5. How does the BWT index reduce work for the GPU?
