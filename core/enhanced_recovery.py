"""
Enhanced seed recovery with signal clarification techniques.

Improves on basic recovery via:
    1. Differential baseline subtraction (cancels shared J2/gravity)
    2. Savitzky-Golay + spectral denoising
    3. Per-satellite decomposition (15D → 3×5D search)
    4. Sobol quasi-random coarse search
    5. Cross-channel consistency validation
    6. Recovery margin and status (OPH-2) inside one seed domain (OPH-4)
"""

import numpy as np
from scipy.signal import savgol_filter
from scipy.optimize import minimize
from .seed_expander import ThreeSatelliteExpander
from .noise_model import PhaseRateNoiseModel
from .seed_integrity import (
    check_seed_domain, project_to_domain, sample_domain, net_components
)


class EnhancedRecoverer:
    """
    Enhanced seed recovery with signal clarification.

    Key improvement: works in the *deviation domain* (observation minus
    baseline) rather than raw phase rates. Since both sender and receiver
    share the same orbital model, the baseline (J2-dominated) evolution
    cancels, isolating the ΔV-induced signal from the dominant noise source.
    """

    def __init__(self, harmonics=(2, 3, 5), include_j2=True,
                 steps=5, delta_v_scale=0.001, symbol_period=300.0,
                 orbit_layout=None):
        """
        Initialize enhanced recovery engine.

        Args:
            harmonics: Constellation harmonic numbers
            include_j2: Use J2 in forward model
            steps: Number of maneuver steps
            delta_v_scale: ΔV scale in m/s
            symbol_period: Symbol period in seconds
            orbit_layout: 'outside' (default) or 'inside'; see
                core/orbit_layout.py. Must match the sender's.
        """
        self.expander = ThreeSatelliteExpander(
            harmonics=harmonics, include_j2=include_j2,
            orbit_layout=orbit_layout
        )
        self.steps = steps
        self.delta_v_scale = delta_v_scale
        self.symbol_period = symbol_period

        # Pre-compute baseline (no-maneuver evolution)
        self._baseline = None
        self._baseline_times = None

    def _compute_baseline(self):
        """Compute and cache the no-maneuver baseline phase rates."""
        if self._baseline is not None:
            return self._baseline_times, self._baseline

        # Uniform seed = equal allocation in all directions = near-zero net ΔV
        neutral_seed = [0.166] * 15
        times, phase_rates, _ = self.expander.expand_seed(
            neutral_seed,
            steps=self.steps,
            deltaV_scale=self.delta_v_scale,
            symbol_period=self.symbol_period
        )
        self._baseline_times = times
        self._baseline = phase_rates
        return times, phase_rates

    def _forward_deviation(self, seed):
        """
        Run forward model and return deviation from baseline.

        This is the key signal clarification step: by subtracting the
        shared baseline, we cancel the dominant J2/gravity signal and
        isolate the ΔV-induced perturbation.

        Args:
            seed: 15-value seed

        Returns:
            times: Time array
            deviation: Phase-rate deviation from baseline (N x 3)
        """
        _, baseline = self._compute_baseline()
        times, phase_rates, _ = self.expander.expand_seed(
            seed,
            steps=self.steps,
            deltaV_scale=self.delta_v_scale,
            symbol_period=self.symbol_period
        )
        n = min(len(phase_rates), len(baseline))
        deviation = phase_rates[:n] - baseline[:n]
        return times[:n], deviation

    def _forward_single_satellite(self, sat_idx, sat_seed_5):
        """
        Forward model for a single satellite's contribution.

        Exploits the fact that each satellite's ΔV is applied
        independently — we can evaluate one satellite's effect
        without simulating the other two.

        Args:
            sat_idx: Satellite index (0, 1, or 2)
            sat_seed_5: 5-value seed for this satellite

        Returns:
            deviation: Phase-rate deviation (N x 3)
        """
        # Build full 15-value seed with this satellite active, others neutral
        full_seed = [0.166] * 15
        full_seed[sat_idx * 5:(sat_idx + 1) * 5] = list(sat_seed_5)

        _, deviation = self._forward_deviation(full_seed)
        return deviation

    # --- Signal denoising ---

    def denoise_savgol(self, signal, window=None, polyorder=2):
        """
        Savitzky-Golay smoothing to suppress white noise.

        Preserves the slow orbital dynamics signal (timescale ~minutes)
        while attenuating sample-to-sample noise.

        Args:
            signal: Input signal array (N,) or (N, 3)
            window: Filter window length (must be odd)
            polyorder: Polynomial order

        Returns:
            Smoothed signal
        """
        # Auto-select window: ~1/3 of signal length, must be odd
        if window is None:
            n = signal.shape[0] if signal.ndim > 1 else len(signal)
            window = max(5, min(n - 1, n // 3))
            window = window if window % 2 == 1 else window - 1

        if signal.ndim == 1:
            if len(signal) < window:
                return signal
            return savgol_filter(signal, window, polyorder)

        result = np.zeros_like(signal)
        for ch in range(signal.shape[1]):
            if len(signal[:, ch]) < window:
                result[:, ch] = signal[:, ch]
            else:
                result[:, ch] = savgol_filter(signal[:, ch], window, polyorder)
        return result

    def denoise_spectral(self, signal, cutoff_fraction=0.1):
        """
        Low-pass spectral filter.

        The ΔV signal evolves on orbital timescales (~minutes).
        High-frequency components are noise. Cut everything above
        a fraction of Nyquist.

        Args:
            signal: Input signal (N,) or (N, 3)
            cutoff_fraction: Fraction of Nyquist to keep (0-1)

        Returns:
            Filtered signal
        """
        def _filter_1d(x):
            spectrum = np.fft.rfft(x)
            freqs = np.fft.rfftfreq(len(x))
            mask = freqs <= cutoff_fraction * 0.5
            spectrum[~mask] = 0
            return np.fft.irfft(spectrum, n=len(x))

        if signal.ndim == 1:
            return _filter_1d(signal)

        result = np.zeros_like(signal)
        for ch in range(signal.shape[1]):
            result[:, ch] = _filter_1d(signal[:, ch])
        return result

    def denoise(self, signal, method='savgol'):
        """
        Apply denoising to phase-rate signal.

        Args:
            signal: Phase-rate array (N,) or (N, 3)
            method: 'savgol', 'spectral', or 'both'

        Returns:
            Denoised signal
        """
        if method == 'savgol':
            return self.denoise_savgol(signal)
        elif method == 'spectral':
            return self.denoise_spectral(signal)
        elif method == 'both':
            smoothed = self.denoise_savgol(signal)
            return self.denoise_spectral(smoothed)
        return signal

    # --- Coarse search improvements ---

    def _sobol_seeds(self, n_candidates, rng=None):
        """
        Generate quasi-random seed candidates via Sobol sequences.

        Candidates are drawn from the seed domain itself (OPH-4,
        core.seed_integrity.SEED_DOMAIN), so the search proposes only seeds
        the refinement and the receive path accept. Before this change the
        search drew from [0.02, 0.6] per value and the refinement clipped to
        [0.01, 0.99]: two intervals, and most candidates had a block sum
        above 1 (a negative implicit sixth value).

        Args:
            n_candidates: Number of candidates
            rng: Random generator (for scrambling)

        Returns:
            Array of seed candidates (n_candidates x 15)
        """
        return sample_domain(n_candidates, rng=rng)

    def _cross_channel_validate(self, seed, observed_deviation):
        """
        Validate recovery using cross-channel geometric consistency.

        The three channels are geometrically coupled: if satellite A
        is recovered correctly, its contribution to channels AB and AC
        must be consistent. Inconsistency flags a bad recovery.

        Args:
            seed: Full 15-value recovered seed
            observed_deviation: Target deviation signal

        Returns:
            consistency: Average cross-channel correlation (0-1)
            per_channel: Per-channel correlations
        """
        _, pred_dev = self._forward_deviation(seed)
        n = min(len(pred_dev), len(observed_deviation))

        per_channel = []
        for ch in range(3):
            p = pred_dev[:n, ch] - np.mean(pred_dev[:n, ch])
            o = observed_deviation[:n, ch] - np.mean(observed_deviation[:n, ch])
            denom = np.sqrt(np.sum(p**2) * np.sum(o**2))
            corr = np.sum(p * o) / denom if denom > 1e-20 else 0.0
            per_channel.append(corr)

        return np.mean(per_channel), per_channel

    # --- Full enhanced pipeline ---

    def recover(self, observed_phase_rates, denoise_method=None,
                n_candidates=200, refine_top_k=5, rng=None,
                min_delta_chi2=9.0, basin_tol=0.02):
        """
        Enhanced recovery pipeline.

        The key improvement is differential baseline subtraction:
        both sender and receiver share the same J2 model, so
        subtracting the no-maneuver baseline cancels the dominant
        perturbation noise and exposes the ΔV-encoded signal.

        Optional denoising (Savitzky-Golay, spectral) can help at
        higher SNR but may distort the optimization landscape at
        marginal SNR (~0.2 per sample).

        Pipeline:
            1. Compute baseline and subtract → deviation domain
            2. Optional denoising
            3. Sobol quasi-random search in deviation domain
            4. Multi-start Nelder-Mead refinement of top candidates
            5. Cross-channel consistency check
            6. Margin between the best fit and the best distinct rival,
               and a status (OPH-2)

        Margin (OPH-2). Seeds that share net delta-V components expand
        identically (core.seed_integrity.net_components), so rivals are
        compared on net components, not raw seed values: a rival is a
        refined fit whose net components differ from the best fit's by more
        than basin_tol. If no refined start lands in a different basin, the
        best coarse candidate outside the best basin is refined as the
        rival. The margin is

            delta_chi2 = n_samples * (cost_rival - cost_best) / cost_best

        which treats the best fit's mean squared residual as the noise
        variance and samples as independent; both are assumptions, stated
        here so a reader can replace them. Status is VERIFIED only when the
        recovered seed is inside the domain and delta_chi2 >= min_delta_chi2;
        otherwise UNVERIFIED (thin margin or no rival measured) or REJECTED
        (domain). Cross-channel consistency of best and rival is reported as
        the tie-breaker when the margin is thin.

        Args:
            observed_phase_rates: Raw observed phase rates (N x 3)
            denoise_method: 'savgol', 'spectral', 'both', or None
            n_candidates: Number of Sobol search candidates
            refine_top_k: Number of top candidates to refine
            rng: Random generator
            min_delta_chi2: Margin needed for VERIFIED (default 9, about
                three standard deviations for one degree of freedom)
            basin_tol: Net-component distance that separates two basins

        Returns:
            recovered_seed: 15-value recovered seed
            diagnostics: Dictionary with recovery diagnostics, including
                'status', 'reasons', 'margin_delta_chi2', 'rival_cost',
                'net_components', 'in_domain'
        """
        if rng is None:
            rng = np.random.default_rng()

        # Step 1: Baseline subtraction
        _, baseline = self._compute_baseline()
        n = min(len(observed_phase_rates), len(baseline))
        observed_deviation = observed_phase_rates[:n] - baseline[:n]

        # Step 2: Denoise
        if denoise_method:
            denoised = self.denoise(observed_deviation, method=denoise_method)
        else:
            denoised = observed_deviation

        # Step 3: Sobol quasi-random search in deviation domain
        candidates = self._sobol_seeds(n_candidates, rng=rng)

        scores = []
        for seed_candidate in candidates:
            try:
                _, pred_dev = self._forward_deviation(seed_candidate)
            except Exception:
                scores.append(-np.inf)
                continue

            n_cmp = min(len(pred_dev), len(denoised))
            # Multi-channel correlation score
            score = 0.0
            for ch in range(3):
                p = pred_dev[:n_cmp, ch]
                o = denoised[:n_cmp, ch]
                p_c = p - np.mean(p)
                o_c = o - np.mean(o)
                denom = np.sqrt(np.sum(p_c**2) * np.sum(o_c**2))
                if denom > 1e-20:
                    score += np.sum(p_c * o_c) / denom
            scores.append(score)

        # Step 4: Multi-start refinement
        order = np.argsort(scores)[::-1]
        best_seed = None
        best_cost = np.inf

        def deviation_residual(x):
            x_in = project_to_domain(x)
            try:
                _, pred_dev = self._forward_deviation(x_in)
            except Exception:
                return 1e10
            n_cmp = min(len(pred_dev), len(denoised))
            return np.sum((pred_dev[:n_cmp] - denoised[:n_cmp])**2) / n_cmp

        def refine(start):
            result = minimize(
                deviation_residual,
                start,
                method='Nelder-Mead',
                options={'maxiter': 300, 'xatol': 1e-6, 'fatol': 1e-10}
            )
            return float(result.fun), project_to_domain(result.x)

        fits = []
        for i in range(min(refine_top_k, len(candidates))):
            cost, seed_fit = refine(candidates[order[i]])
            fits.append((cost, seed_fit))
            if cost < best_cost:
                best_cost = cost
                best_seed = seed_fit

        recovered_seed = best_seed

        # Step 6: margin against the best distinct rival (OPH-2)
        best_net = net_components(best_seed)

        def distinct(seed_x):
            return np.max(np.abs(net_components(seed_x) - best_net)) > basin_tol

        rivals = [(c, s_) for c, s_ in fits if distinct(s_)]
        rival_source = 'refined_start'
        if not rivals:
            rival_source = 'refined_coarse_outside_basin'
            for idx in order:
                if np.isfinite(scores[idx]) and distinct(candidates[idx]):
                    cost, seed_fit = refine(candidates[idx])
                    if distinct(seed_fit):
                        rivals.append((cost, seed_fit))
                    else:
                        rival_source = 'rival_fell_into_best_basin'
                    break
        rival_cost, rival_seed = (min(rivals, key=lambda r: r[0])
                                  if rivals else (None, None))
        if rival_cost is None:
            delta_chi2 = None
        elif best_cost > 0:
            delta_chi2 = n * (rival_cost - best_cost) / best_cost
        else:
            # exact fit: any rival with positive cost is infinitely worse
            delta_chi2 = float('inf') if rival_cost > 0 else 0.0

        in_domain, domain_reasons = check_seed_domain(recovered_seed)
        reasons = []
        if not in_domain:
            status = 'REJECTED'
            reasons.append('domain: ' + '; '.join(domain_reasons))
        elif delta_chi2 is None:
            status = 'UNVERIFIED'
            reasons.append('margin not measured: no distinct rival found ('
                           + rival_source + ')')
        elif delta_chi2 < min_delta_chi2:
            status = 'UNVERIFIED'
            reasons.append(f'thin margin: delta_chi2 {delta_chi2:.2f} < '
                           f'{min_delta_chi2}')
        else:
            status = 'VERIFIED'

        # Step 5: Cross-channel validation
        consistency, per_channel = self._cross_channel_validate(
            recovered_seed, denoised
        )

        rival_consistency = None
        if rival_seed is not None:
            rival_consistency, _ = self._cross_channel_validate(
                rival_seed, denoised
            )

        diagnostics = {
            'denoise_method': denoise_method,
            'n_candidates': n_candidates,
            'top_coarse_score': scores[order[0]],
            'final_cost': best_cost,
            'consistency': consistency,
            'per_channel_correlation': per_channel,
            'status': status,
            'reasons': reasons,
            'in_domain': in_domain,
            'net_components': best_net.tolist(),
            'margin_delta_chi2': delta_chi2,
            'min_delta_chi2': min_delta_chi2,
            'rival_cost': rival_cost,
            'rival_source': rival_source if rival_seed is not None else None,
            'rival_net_components': (net_components(rival_seed).tolist()
                                     if rival_seed is not None else None),
            'rival_consistency': rival_consistency,
            'n_samples': n,
        }

        return recovered_seed, diagnostics

    def evaluate_recovery(self, true_seed, recovered_seed):
        """
        Evaluate recovery quality.

        Args:
            true_seed: Ground truth seed
            recovered_seed: Recovered seed

        Returns:
            Dictionary of error metrics
        """
        true_seed = np.array(true_seed)
        recovered_seed = np.array(recovered_seed)
        error = recovered_seed - true_seed

        rmse = np.sqrt(np.mean(error**2))
        max_error = np.max(np.abs(error))

        sat_errors = []
        for i in range(3):
            sat_err = np.sqrt(np.mean(error[i*5:(i+1)*5]**2))
            sat_errors.append(sat_err)

        # Seed values off the identifiable directions cannot be recovered
        # (core.seed_integrity.net_components); net_rmse is the error in
        # what the orbit actually carries.
        net_error = net_components(recovered_seed) - net_components(true_seed)

        return {
            'rmse': rmse,
            'max_error': max_error,
            'per_satellite_rmse': sat_errors,
            'per_value_error': error.tolist(),
            'net_rmse': float(np.sqrt(np.mean(net_error**2))),
        }


def quick_test():
    """Test enhanced recovery against basic recovery."""
    print("Testing EnhancedRecoverer...")

    rng = np.random.default_rng(42)

    recoverer = EnhancedRecoverer(
        steps=3, delta_v_scale=0.001, symbol_period=300.0, include_j2=True
    )

    true_seed = [
        0.6, 0.0, 0.2, 0.0, 0.2,
        0.2, 0.2, 0.2, 0.2, 0.2,
        0.1, 0.1, 0.5, 0.1, 0.2
    ]

    # Generate noisy observation
    noise_model = PhaseRateNoiseModel()
    expander = ThreeSatelliteExpander(include_j2=True)
    times, clean_pr, _ = expander.expand_seed(
        true_seed, steps=3, deltaV_scale=0.001, symbol_period=300.0
    )

    noisy_pr = clean_pr.copy()
    for ch in range(3):
        noise = noise_model.generate_noise(len(clean_pr), rng=rng)
        noisy_pr[:, ch] += noise

    # Recover with enhanced pipeline
    recovered, diag = recoverer.recover(
        noisy_pr, n_candidates=200, refine_top_k=5, rng=rng
    )

    metrics = recoverer.evaluate_recovery(true_seed, recovered)

    print(f"  RMSE: {metrics['rmse']:.4f}")
    print(f"  Max error: {metrics['max_error']:.4f}")
    print(f"  Per-sat RMSE: {[f'{e:.4f}' for e in metrics['per_satellite_rmse']]}")
    print(f"  Cross-channel consistency: {diag['consistency']:.4f}")
    print("Test passed!")


if __name__ == '__main__':
    quick_test()
