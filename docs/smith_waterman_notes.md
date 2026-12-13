# Smith-Waterman Notes - Revati
## What is Scoring Matrix?
It is just a table of marks.
- If both letters are same, +2
- If letters are different, -1
- If one letter is missing, -2 (gap)

## How does it work?
1. It makes one big table, called H.
2. It fills the table.
3. If the number becomes negative, it puts 0. So it leaves the bad part and takes only the good part. That is why it is called LOCAL.
4. Then it finds the biggest number.
5. From there it goes back. This is called traceback.

## What did I do?
I added 3 new tests.
- I hide a read in phiX and found it back
- Even if 1 letter was wrong, it still found it
- Long read test
All 12 tests passed.