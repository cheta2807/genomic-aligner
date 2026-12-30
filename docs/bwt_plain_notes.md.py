# BWT Plain Notes

- How the transform is built: Append `$` to the input text, generate rotations, sort them, and take the last column.
- Why `$` cannot be in the input: It marks the end of the sequence, so having it inside the text breaks decoding and boundary checks.
-