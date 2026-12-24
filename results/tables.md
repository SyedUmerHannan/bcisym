
**E1/E6**

| Design | A_G (nats) | max H2 (noise-free) | H2_min (noisy law) | entropy loss (bits) | n necessary | n sufficient | n95 measured |
| --- | --- | --- | --- | --- | --- | --- | --- |
| regular uniform | 0.0008 | 0.0008 | ~0 (below MC noise) | 0.000 | 3836756.4 | 26354685.2 | not reached |
| regular skew eps=0.03 | 0.0071 | 0.0057 | ~0 (below MC noise) | 0.000 | 10643.3 | 73108.9 | not reached |
| regular skew eps=0.06 | 0.0143 | 0.0132 | 0.0003 | 0.001 | 2614.7 | 17960.7 | not reached |
| regular skew eps=0.1 | 0.0247 | 0.0231 | 0.0008 | 0.002 | 1040.4 | 7146.5 | 3200 |
| regular skew eps=0.2 | 0.0544 | 0.0513 | 0.0032 | 0.010 | 260.8 | 1791.2 | 800 |
| regular skew eps=0.4 | 0.1266 | 0.1187 | 0.0129 | 0.043 | 63.7 | 437.6 | 200 |
| regular skew eps=0.8 | 0.3317 | 0.2884 | 0.0587 | 0.217 | 13.7 | 94.3 | 50 |
| irregular uniform | 0.1731 | 0.1514 | 0.0230 | 0.000 | 35.7 | 245.3 | 200 |

**E2 (n=400)**

| layout | m=3 | m=4 | m=6 | m=8 | m=12 |
| --- | --- | --- | --- | --- | --- |
| regular uniform | 0.183 | 0.233 | 0.083 | 0.100 | 0.017 |
| irregular geometry | 1.000 | 1.000 | 1.000 | 1.000 | 0.950 |
| regular + freq skew 0.3 | 1.000 | 1.000 | 1.000 | 0.933 | 0.733 |

**E3**

| method | labels/day | mean | median | catastrophic |
| --- | --- | --- | --- | --- |
| label-free, regular uniform (8) | 0 | 1.8684 | 1.9942 | 0.933 |
| label-free, irregular geometry (8) | 0 | 0.1636 | 0.0695 | 0.040 |
| label-free, regular + freq skew 0.3 (8) | 0 | 0.7539 | 0.0822 | 0.340 |
| second-order only | 0 | 1.8320 | 1.9970 | 0.953 |
| supervised daily recal | 10 | 0.0923 | 0.0927 | 0.000 |
| supervised daily recal | 20 | 0.0512 | 0.0508 | 0.000 |
| supervised daily recal | 50 | 0.0304 | 0.0300 | 0.000 |
| supervised daily recal | 100 | 0.0200 | 0.0193 | 0.000 |
| supervised daily recal | 200 | 0.0144 | 0.0141 | 0.000 |

**E4 (3-D)**

| design | n | success | mean err | median err |
| --- | --- | --- | --- | --- |
| octahedron uniform | 400 | 0.033 | 2.544 | 2.646 |
| octahedron freq-skewed | 400 | 0.567 | 0.890 | 0.063 |
| irregular 6 directions | 400 | 1.000 | 0.033 | 0.031 |

**E5: reference estimated from labeled day-0 samples**

| design | 100 | 300 | 1000 | 5000 |
| --- | --- | --- | --- | --- |
| regular uniform (8) | 0.07 | 0.07 | 0.03 | 0.05 |
| irregular geometry (8) | 0.23 | 0.98 | 1.00 | 1.00 |
| regular + freq skew 0.3 (8) | 0.38 | 0.43 | 0.65 | 0.90 |

**E5: visit-frequency change (lognormal sigma)**

| design | 0.0 | 0.25 | 0.5 | 1.0 |
| --- | --- | --- | --- | --- |
| regular uniform (8) | 0.03 | 0.02 | 0.02 | 0.10 |
| irregular geometry (8) | 1.00 | 0.99 | 0.40 | 0.03 |
| regular + freq skew 0.3 (8) | 1.00 | 0.20 | 0.25 | 0.00 |

**E5: angular concentration kappa at test (design 20)**

| design | 8 | 20 | 50 |
| --- | --- | --- | --- |
| regular uniform (8) | 0.00 | 0.05 | 0.03 |
| irregular geometry (8) | 0.98 | 1.00 | 1.00 |
| regular + freq skew 0.3 (8) | 0.70 | 0.98 | 1.00 |

**E5c diagnosis**

| sigma_f | case | success |
| --- | --- | --- |
| 0.25 | 1 own-whitening, fixed weights | 0.8 |
| 0.25 | 2 design-whitening, fixed weights | 1.0 |
| 0.25 | 3 design-whitening, weight-free | 1.0 |
| 0.25 | 4 own-whitening, oracle density | 1.0 |
| 0.5 | 1 own-whitening, fixed weights | 0.417 |
| 0.5 | 2 design-whitening, fixed weights | 1.0 |
| 0.5 | 3 design-whitening, weight-free | 1.0 |
| 0.5 | 4 own-whitening, oracle density | 1.0 |
| 1.0 | 1 own-whitening, fixed weights | 0.217 |
| 1.0 | 2 design-whitening, fixed weights | 0.967 |
| 1.0 | 3 design-whitening, weight-free | 0.983 |
| 1.0 | 4 own-whitening, oracle density | 1.0 |

**E5d affine refinement**

| sigma_f | estimator | success | median RMSE |
| --- | --- | --- | --- |
| 0.0 | orthogonal only | 1.0 | 0.145 |
| 0.0 | affine-refined | 1.0 | 0.153 |
| 0.25 | orthogonal only | 0.85 | 0.192 |
| 0.25 | affine-refined | 1.0 | 0.168 |
| 0.5 | orthogonal only | 0.325 | 1.444 |
| 0.5 | affine-refined | 0.7 | 0.208 |
| 1.0 | orthogonal only | 0.1 | 1.975 |
| 1.0 | affine-refined | 0.225 | 1.926 |

**E7 letters**

| arrangement | A_G | H2_min | n nec. | n suff. | entropy (bits) | n | success |
| --- | --- | --- | --- | --- | --- | --- | --- |
| alphabetical order | 0.3279 | 0.04697 | 17 | 144 | 4.177 | 200 | 1.0 |
| alphabetical order | 0.3279 | 0.04697 | 17 | 144 | 4.177 | 800 | 1.0 |
| alphabetical order | 0.3279 | 0.04697 | 17 | 144 | 4.177 | 3200 | 1.0 |
| random order (seed 1) | 0.4378 | 0.04141 | 20 | 164 | 4.177 | 200 | 1.0 |
| random order (seed 1) | 0.4378 | 0.04141 | 20 | 164 | 4.177 | 800 | 1.0 |
| random order (seed 1) | 0.4378 | 0.04141 | 20 | 164 | 4.177 | 3200 | 1.0 |

**E8b optimized skew**

| budget (bits) | design | loss (bits) | H2_min (fresh, noisy) | n sufficient | recovery at n=400 |
| --- | --- | --- | --- | --- | --- |
| 0.005 | golden-ratio skew | 0.0050 | 0.00164 | 3475 | 0.60 |
| 0.005 | optimized skew | 0.0057 | 0.00428 | 1329 | 0.80 |
| 0.02 | golden-ratio skew | 0.0200 | 0.00612 | 929 | 0.98 |
| 0.02 | optimized skew | 0.0207 | 0.01574 | 360 | 1.00 |
| 0.05 | golden-ratio skew | 0.0500 | 0.01477 | 383 | 1.00 |
| 0.05 | optimized skew | 0.0509 | 0.03592 | 156 | 1.00 |
| 0.15 | golden-ratio skew | 0.1500 | 0.04165 | 134 | 1.00 |
| 0.15 | optimized skew | 0.1504 | 0.07958 | 69 | 1.00 |