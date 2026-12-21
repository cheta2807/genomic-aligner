# Team Onboarding (do this once)

Repo: https://github.com/cheta2807/genomic-aligner

## 1. Accept the invitation
Check your email or https://github.com/notifications and accept the collaborator invite.

## 2. Clone and set up (PowerShell)
```powershell
cd ~\Documents
git clone https://github.com/cheta2807/genomic-aligner.git
cd genomic-aligner
git checkout develop
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest
```
You should see all tests pass. If activation is blocked, run
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and try again.

Set your Git identity once:
```powershell
git config --global user.name "Your Name"
git config --global user.email "your-github-email@example.com"
```

## 3. Prepare test data (data files are git-ignored, so everyone runs this)
```powershell
curl.exe -o data\raw\phix.fasta "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=NC_001422.1&rettype=fasta&retmode=text"
python scripts\simulate_reads.py data\raw\phix.fasta data\raw\reads.fastq --n 5000 --length 100
```

## 4. Create your feature branch from develop
```powershell
git checkout develop
git pull
git checkout -b feature/your-task-name
```

## 5. Daily routine
```powershell
git add .
git commit -m "feat: short description"
git push -u origin feature/your-task-name
```
Then open a pull request into `develop` on GitHub and ask a teammate to review it.

## Week 1 assignments
| Person | Task | Branch |
|---|---|---|
| Chetan (lead) | Repo, README, FASTA/FASTQ reader, check on real data | `feature/fasta-reader` |
| Revati | Smith-Waterman baseline and tests (`python/baseline/`) | `feature/smith-waterman-baseline` |
| Akshat | Numba CUDA hello kernel (`python/gpu/`), then study the Smith-Waterman GPU design | `feature/cuda-hello-kernel` |
| Anithaa | BWT / suffix array study and a tiny plain-Python BWT (`python/pipeline/` for now) | `feature/bwt-prototype` |

Scoring scheme everyone must use: **match +2, mismatch -1, gap -2**.
