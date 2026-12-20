| Model | Format | Metric | Without imatrix | With imatrix | Change | 95% interval |
|---|---|---|---|---|---|---|
| qwen3.5-0.8b | Q4_0 | mmlu accuracy % | 33.3 | 41.6 | +8.3 pts | +5.9 to +10.7 |
| qwen3.5-0.8b | Q4_0 | mmlu same answer as BF16 % | 59.4 | 74.2 | +14.8 pts | +12.0 to +17.6 |
| qwen3.5-0.8b | Q4_K_M | mmlu accuracy % | 47.1 | 40.7 | -6.4 pts | -9.1 to -3.7 |
| qwen3.5-0.8b | Q4_K_M | mmlu same answer as BF16 % | 74.2 | 78.7 | +4.5 pts | +1.0 to +8.0 |
| qwen3.5-2b | Q4_0 | mmlu accuracy % | 55.8 | 56.7 | +0.9 pts | -1.5 to +3.3 |
| qwen3.5-2b | Q4_0 | mmlu same answer as BF16 % | 77.9 | 80.8 | +2.9 pts | +0.2 to +5.6 |
| qwen3.5-2b | Q4_K_M | mmlu accuracy % | 58.6 | 59.3 | +0.7 pts | -1.7 to +3.1 |
| qwen3.5-2b | Q4_K_M | mmlu same answer as BF16 % | 79.8 | 84.6 | +4.8 pts | +2.0 to +7.6 |
| qwen3.5-4b | Q4_0 | mmlu accuracy % | 69.6 | 71.1 | +1.5 pts | -0.3 to +3.3 |
| qwen3.5-4b | Q4_0 | mmlu same answer as BF16 % | 88.4 | 90.7 | +2.3 pts | +0.4 to +4.2 |
| qwen3.5-4b | Q4_K_M | mmlu accuracy % | 73.0 | 72.2 | -0.8 pts | -2.3 to +0.7 |
| qwen3.5-4b | Q4_K_M | mmlu same answer as BF16 % | 89.8 | 92.2 | +2.4 pts | +0.6 to +4.2 |
| qwen3.5-0.8b | Q4_0 | gsm8k accuracy % | 49.0 | 50.5 | +1.5 pts | -6.3 to +9.3 |
| qwen3.5-0.8b | Q4_0 | gsm8k same answer as BF16 % | 40.5 | 42.0 | +1.5 pts | -5.2 to +8.2 |
| qwen3.5-0.8b | Q4_K_M | gsm8k accuracy % | 49.5 | 47.0 | -2.5 pts | -9.6 to +4.6 |
| qwen3.5-0.8b | Q4_K_M | gsm8k same answer as BF16 % | 44.0 | 43.5 | -0.5 pts | -6.9 to +5.9 |
| qwen3.5-2b | Q4_0 | gsm8k accuracy % | 67.5 | 71.5 | +4.0 pts | -2.8 to +10.8 |
| qwen3.5-2b | Q4_0 | gsm8k same answer as BF16 % | 66.0 | 70.5 | +4.5 pts | -2.5 to +11.5 |
| qwen3.5-2b | Q4_K_M | gsm8k accuracy % | 69.5 | 76.5 | +7.0 pts | +0.3 to +13.7 |
| qwen3.5-2b | Q4_K_M | gsm8k same answer as BF16 % | 69.0 | 75.5 | +6.5 pts | +0.1 to +12.9 |
| qwen3.5-4b | Q4_0 | gsm8k accuracy % | 85.5 | 88.0 | +2.5 pts | -1.5 to +6.5 |
| qwen3.5-4b | Q4_0 | gsm8k same answer as BF16 % | 86.5 | 87.0 | +0.5 pts | -3.5 to +4.5 |
| qwen3.5-4b | Q4_K_M | gsm8k accuracy % | 84.0 | 87.0 | +3.0 pts | -1.8 to +7.8 |
| qwen3.5-4b | Q4_K_M | gsm8k same answer as BF16 % | 84.5 | 86.5 | +2.0 pts | -2.6 to +6.6 |
| qwen3.5-0.8b | Q4_0 | prefill 2048 tok/s | 2129.4 | 2105.7 | -1.1 % |  |
| qwen3.5-0.8b | Q4_0 | decode @2k tok/s | 91.4 | 91.2 | -0.2 % |  |
| qwen3.5-0.8b | Q4_K_M | prefill 2048 tok/s | 1865.5 | 1868.7 | +0.2 % |  |
| qwen3.5-0.8b | Q4_K_M | decode @2k tok/s | 79.0 | 78.8 | -0.3 % |  |
| qwen3.5-2b | Q4_0 | prefill 2048 tok/s | 1382.9 | 1379.8 | -0.2 % |  |
| qwen3.5-2b | Q4_0 | decode @2k tok/s | 58.2 | 58.3 | +0.2 % |  |
| qwen3.5-2b | Q4_K_M | prefill 2048 tok/s | 1168.0 | 1168.6 | +0.1 % |  |
| qwen3.5-2b | Q4_K_M | decode @2k tok/s | 48.9 | 48.7 | -0.4 % |  |
| qwen3.5-4b | Q4_0 | prefill 2048 tok/s | 571.3 | 572.5 | +0.2 % |  |
| qwen3.5-4b | Q4_0 | decode @2k tok/s | 24.4 | 24.4 | +0.0 % |  |
| qwen3.5-4b | Q4_K_M | prefill 2048 tok/s | 482.1 | 482.8 | +0.1 % |  |
| qwen3.5-4b | Q4_K_M | decode @2k tok/s | 19.0 | 19.1 | +0.5 % |  |
| qwen3.5-0.8b | Q4_0 | mean KLD vs F16 | 0.118816 | 0.088854 | -25.2 % |  |
| qwen3.5-0.8b | Q4_0 | same top token as F16 % | 82.176 | 84.196 | +2.02 pts |  |
| qwen3.5-0.8b | Q4_0 | perplexity (F16 = 16.512) | 20.08371 | 19.124489 | -4.78 % |  |
| qwen3.5-0.8b | Q4_K_M | mean KLD vs F16 | 0.05983 | 0.035888 | -40.0 % |  |
| qwen3.5-0.8b | Q4_K_M | same top token as F16 % | 87.176 | 89.941 | +2.77 pts |  |
| qwen3.5-0.8b | Q4_K_M | perplexity (F16 = 16.512) | 17.299701 | 17.18412 | -0.67 % |  |
| qwen3.5-2b | Q4_0 | mean KLD vs F16 | 0.077518 | 0.058718 | -24.3 % |  |
| qwen3.5-2b | Q4_0 | same top token as F16 % | 86.118 | 87.765 | +1.65 pts |  |
| qwen3.5-2b | Q4_0 | perplexity (F16 = 11.047) | 12.019897 | 11.863794 | -1.3 % |  |
| qwen3.5-2b | Q4_K_M | mean KLD vs F16 | 0.042467 | 0.02674 | -37.0 % |  |
| qwen3.5-2b | Q4_K_M | same top token as F16 % | 89.5 | 91.676 | +2.18 pts |  |
| qwen3.5-2b | Q4_K_M | perplexity (F16 = 11.047) | 11.444265 | 11.368207 | -0.66 % |  |
| qwen3.5-4b | Q4_0 | mean KLD vs F16 | 0.06084 | 0.048748 | -19.9 % |  |
| qwen3.5-4b | Q4_0 | same top token as F16 % | 88.5 | 89.99 | +1.49 pts |  |
| qwen3.5-4b | Q4_0 | perplexity (F16 = 8.565) | 8.978399 | 8.888319 | -1.0 % |  |
| qwen3.5-4b | Q4_K_M | mean KLD vs F16 | 0.040136 | 0.023515 | -41.4 % |  |
| qwen3.5-4b | Q4_K_M | same top token as F16 % | 91.039 | 93.118 | +2.08 pts |  |
| qwen3.5-4b | Q4_K_M | perplexity (F16 = 8.565) | 8.896456 | 8.717476 | -2.01 % |  |
