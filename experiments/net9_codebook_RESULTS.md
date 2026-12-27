# 9-value seed with a codebook: results (2026-12-16)

Branch-only experiment for Pathfinder P1 (encoding over what the orbit carries) and P2 (operating point). Script: `experiments/net9_codebook.py`; raw numbers: `net9_codebook_results.json`, `net9_codebook_results_wide.json`. Nothing in `core/` was changed.

Note 2026-12-26: every number here was measured on the old inside orbits. The default has moved outside the Earth ([docs/ORBIT_LAYOUT.md](../docs/ORBIT_LAYOUT.md)). To reproduce: `PHYCOM_ORBIT_LAYOUT=inside python experiments/net9_codebook.py`.

```
setup       9-value net seed (a, b, c per satellite) -> canonical 15-value seed with no opposing
            thrust -> unchanged ThreeSatelliteExpander; codebook = greedy farthest-point pick
            over expanded waveforms from a pool of 216 octahedron-vertex patterns + 1024 interior
            points; decode = nearest waveform; noise = PhaseRateNoiseModel (white + coloured
            ionospheric); 400 trials per row; bits = Fano lower bound log2M - h(Pe) - Pe log2(M-1)

operating point                    obs. time   best row                    bits per seed (lower bound)
default: 1 mm/s scale, 3 steps     900 s       M=64,  Pe 5.0%              5.4
2 mm/s scale, 3 steps              900 s       M=128, Pe 0.75%             6.9
2 mm/s scale, 6 steps              1800 s      M=512, Pe 0.25%             9.0  (not saturated; pool-limited)

for comparison
README claim                                    120 bits per 15-value seed
identifiable upper bound (resolution count)     72 bits (9 values x 8 bits)
continuous 15-value recovery, default point     net RMSE 0.293 vs 0.315 random guess; its fits
                                                reach lower residual cost than the true seed
                                                (noise is fitted), so per-value precision is lost
```

Reading:

- At the default point the channel carries about 5 bits per seed when the message is a well-separated codebook. The continuous 15-value recovery loses this because it tries to estimate every value finely; at this SNR the nearby seeds are inside the noise.
- Doubling delta-V adds about 1.5 bits; doubling observation time on top adds about 2 more. Both cost propellant (each step burns the full budget).
- The 15-value format cannot do better than the 9-value one: its extra 6 values are aliases with identical waveforms.

Not tested: a decoder whitened for the coloured noise; codebook designs other than greedy selection from this pool; model mismatch between sender and receiver (the decoder knows the exact expander); real tracking noise (P6).
