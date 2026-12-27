# BWT and FM-Index Notes

**What it is.** The Burrows-Wheeler Transform (BWT) rearranges a genome string
so that it is easy to search. We sort all suffixes of the text, then take the
character just before each sorted suffix. For "banana" the result is "annb$aa".
The transform can be reversed to get the original text back.

**FM-index.** We keep the BWT, the suffix array (start positions of the sorted
suffixes) and small count tables. To find a pattern we do a backward search:
we process it from the last letter to the first and narrow a range of sorted
suffixes at each step. The time depends on the pattern length, not on the
genome length.

**Why the aligner needs it.** Aligning every read against the whole genome with
Smith-Waterman is too slow. We take short seeds (12 bases) from each read, look
them up in the FM-index, and get candidate positions. Only those candidates are

sent to the GPU for full alignment. Seeds with sequencing errors simply don't
match, but clean seeds still point to the right position.

**Limits of this prototype.** The suffix array is built by sorting, which is
fine for small genomes like phiX (about 5 kb) but too slow for large genomes.
Week 3 replaces it with a faster Cython version.

**Covered by the lead.** This prototype was added by the team lead while the
BWT task was pending. Anithaa can extend it with her own tests and notes.