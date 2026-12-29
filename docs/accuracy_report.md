# GPU Accuracy Report - Revati

# What I tested
I added tests/test_gpu_accuracy_extra.py with 5 tests.
Each test checks GPU score is equal to baseline score.

# Test cases
- Lowercase sequences like acgt
- Sequences with N characters
- Empty sequence
- Maximum length 256 sequence
- Simulated phiX reads

# Result on Colab
I ran the tests on Google Colab with Tesla T4 GPU.
Command: pytest tests/test_gpu_accuracy_extra.py -v
Result: 5 passed in 5.43s

# Conclusion
GPU kernel gives same score as baseline for all these cases.