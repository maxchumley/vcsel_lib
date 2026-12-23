"""Compiled deterministic ABM4. Optional CPU backend for vcsel_lib, independent of the RL package."""

import numpy as np
from numba import njit
from math import sin, cos, sqrt


@njit(cache=True, inline="always")
def total(a, m):
    # Match the grouping of NumPy contiguous sums for 3–9 entries.
    if 8 <= m <= 9:
        x = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]))
        return x if m == 8 else x + a[8]
    x = 0.0
    for i in range(m):
        x += a[i]
    return x


@njit(cache=True, inline="always")
def _drift(n, den, gain, par):
    # Seven entries are also accepted by the original standard-LK RHS API.
    if len(par) == 7 or par[-1] == 0:
        return 0.5 * par[5] * gain
    drift = 0.5 * par[5] * (n - par[-2])
    return drift if par[-1] == 1 else drift / den


@njit(cache=True, error_model="numpy")
def rhs(x, f, r, ph, k, angle, det, ramp, par, skip, A, B, edges=None):
    T, s, p, bn, bc, alpha, coupling = par[:7]
    m = len(det)
    for i in range(m):
        q = 3 * i
        n = x[q]
        S = max(x[q + 1], 1e-11)
        root = sqrt(S)
        den = 1 + s * S
        gain = (1 + n) / den - 1
        f[q] = (1 / T) * (p - n - (1 + n) * S / den)
        # CSR visits enabled sources in the original order. Preserve the
        # exact arithmetic and per-link limiter, even for strongly driven hubs.
        first, last = (0, m) if edges is None else (edges[0][i], edges[0][i+1])
        for pos in range(first, last):
            j = pos if edges is None else edges[1][pos]
            slot = pos - first
            if edges is None and skip and k[i, j] == 0:
                A[slot] = B[slot] = 0.0
                continue
            a = ph[j] - x[q + 2] - angle[i, j]
            w = k[i, j] * ramp
            A[slot] = w * (root * r[j]) * cos(a)
            B[slot] = w * min(10.0, r[j] / root) * sin(a)
        if edges is None:
            power, phase = total(A, m), total(B, m)
        else:
            # total() uses a special summation tree for M=8 and 9 only.
            power = phase = 0.
            for slot in range(last-first):
                power += A[slot]
                phase += B[slot]
        f[q + 1] = (gain * S + bn * n + bc) + coupling * 2 * power
        f[q + 2] = (
            0.0 if S < 1e-8 else (_drift(n, den, gain, par) + det[i]) + coupling * phase
        )


@njit(cache=True, inline="always")
def _delayed(t, buf, kl, coeffs, r, ph):
    a, b, c, e = coeffs
    L, m = len(buf), len(r)
    i = t - kl
    for j in range(m):
        q = j * 3 + 1
        r[j] = sqrt(
            max(
                a * buf[max(0, i - 2) % L, q]
                + b * buf[max(0, i - 1) % L, q]
                + c * buf[max(0, i) % L, q]
                + e * buf[(i + 1) % L, q],
                1e-11,
            )
        )
        q += 1
        ph[j] = (
            a * buf[max(0, i - 2) % L, q]
            + b * buf[max(0, i - 1) % L, q]
            + c * buf[max(0, i) % L, q]
            + e * buf[(i + 1) % L, q]
        )


@njit(cache=True, error_model="numpy")
def _source_fields(start, stop, buf, kl, coeffs, roots, phases, source, maxima):
    """Form delayed complex fields only from already committed time steps."""
    for row in range(stop - start):
        r, ph = roots[row], phases[row]
        _delayed(start + row, buf, kl, coeffs, r, ph)
        largest = 0.
        for j in range(len(r)):
            largest = max(largest, r[j])
            source[row, j] = r[j] * complex(cos(ph[j]), sin(ph[j]))
        maxima[row] = largest


@njit(cache=True, error_model="numpy")
def _field_rhs(x, f, r, ph, k, angle, det, ramp, par, skip, A, B, fields, row, edges):
    if fields is None:
        rhs(x, f, r, ph, k, angle, det, ramp, par, skip, A, B, edges)
        return
    incoming, maxima = fields
    T, s, p, bn, bc, alpha, coupling = par[:7]
    for i in range(len(det)):
        q = 3 * i
        n = x[q]
        S = max(x[q+1], 1e-11)
        root = sqrt(S)
        den = 1 + s * S
        gain = (1 + n) / den - 1
        f[q] = (1 / T) * (p - n - (1 + n) * S / den)
        # Rotate the summed field by the current receiver phase. The delayed
        # field is identical for predictor, corrector and post-clipping RHS.
        v = incoming[i, row]
        c, sphi = cos(x[q+2]), sin(x[q+2])
        power = ramp * root * (v.real * c + v.imag * sphi)
        f[q+1] = (gain * S + bn * n + bc) + coupling * 2 * power
        if S < 1e-8:
            f[q+2] = 0.
            continue
        if maxima[row] / root <= 10.:
            phase = ramp * (v.imag * c - v.real * sphi) / root
        else:
            # The ratio limiter is per link, so it cannot be applied to the sum.
            phase = 0.
            for j in range(len(det)):
                if k[i, j] != 0:
                    phase += (k[i, j] * ramp * min(10., r[j] / root)
                              * sin(ph[j] - x[q+2] - angle[i, j]))
        f[q+2] = (_drift(n, den, gain, par) + det[i]) + coupling * phase


@njit(cache=True, error_model="numpy")
def _advance(start, stop, buf, F, k, angle, delta, ramp, par, dt, kl, every, skip,
             coeffs, guess, temp, r, ph, A, B, Y, Z, fields, roots, phases, edges, corrections, floor_photons, schedule):
    L, d = buf.shape
    m = d // 3
    for t in range(start, stop):
        if len(schedule):
            k = schedule[t]
        x = buf[t % L]
        f = F[t % 4]
        if t < L and t % every == 0:
            delayed = buf[max(0, t - L // 2)]
            for j in range(m):
                r[j] = sqrt(max(delayed[j * 3 + 1], 1e-11))
                ph[j] = delayed[j * 3 + 2]
            rhs(x, temp, r, ph, k, angle, delta, ramp[t], par, skip, A, B, edges)
            Y[t // every] = x
            Z[t // every] = temp[2::3]
        # Seed the four derivative slots from the end of the free-running history.
        if t < L - 4:
            continue
        row = t - start
        if fields is None:
            _delayed(t, buf, kl, coeffs, r, ph)
        else:
            r = roots[row]
            ph = phases[row]
        # The oldest derivative stays in f until the predictor consumes it.
        if t >= L:
            prev = buf[(t - 1) % L]
            fn = F[(t - 1) % 4]
            fm = F[(t - 2) % 4]
            fl = F[(t - 3) % 4]
            for j in range(d):
                guess[j] = prev[j] + dt / 24 * (
                    55 * fn[j] - 59 * fm[j] + 37 * fl[j] - 9 * f[j]
                )
            for correction in range(corrections):
                _field_rhs(guess, temp, r, ph, k, angle, delta, ramp[t], par, skip,
                           A, B, fields, row, edges)
                change = 0.
                for j in range(d):
                    x[j] = prev[j] + dt / 24 * (
                        9 * temp[j] + 19 * fn[j] - 5 * fm[j] + fl[j]
                    )
                    if correction + 1 < corrections:
                        change = max(change, abs(x[j] - guess[j]))
                        guess[j] = x[j]
                if change < 1e-10:
                    break
        _field_rhs(x, f, r, ph, k, angle, delta, ramp[t], par, skip, A, B, fields, row, edges)
        if t >= L:
            if t % every == 0:
                Z[t // every] = f[2::3]
            clipped = False
            for j in range(1, d, 3):
                if floor_photons and x[j] < 1e-11:
                    x[j] = 1e-11
                    clipped = True
            if clipped:
                _field_rhs(x, f, r, ph, k, angle, delta, ramp[t], par, skip, A, B, fields, row, edges)
            if t % every == 0:
                Y[t // every] = x


def integrate(h, K, angles, det, ramp, par, dt, lag, every, skip, *, bar=None,
              large_array=False, final_history=None, corrections=1, floor_photons=True,
              interpolation="lagrange4", schedule=None):
    count, L, d = h.shape
    m = d // 3
    steps = len(ramp)
    ns = (steps + every - 1) // every
    Y = np.empty((count, ns, d))
    Z = np.empty((count, ns, m))
    kl = int(lag)
    u = lag - kl
    a, b, c, e = (
        (u - 1) * u * (u + 1) / 6,
        (2 - u) * u * (u + 1) / 2,
        (2 - u) * (1 - u) * (1 + u) / 2,
        -(2 - u) * (1 - u) * u / 6,
    )
    if interpolation is None:
        kl = L // 2
        a, b, c, e = 0., 0., 1., 0.
    elif interpolation == "linear":
        a, b, c, e = 0., u, 1. - u, 0.
    if schedule is None:
        schedule = np.empty((0, m, m))
    buf = np.empty((L, d))
    F = np.empty((4, d))
    guess = np.empty(d)
    temp = np.empty(d)
    r = np.empty(m)
    ph = np.empty(m)
    A = np.empty(m)
    B = np.empty(m)
    # For row t the latest stencil point is t-kl+1. A block of at most
    # kl-1 steps therefore has no dependence on a new predictor/corrector.
    block_size = min(256, kl - 1) if large_array else 1
    roots = np.empty((block_size, m))
    phases = np.empty_like(roots)
    maxima = np.empty(block_size)
    source = np.empty((block_size, m), dtype=np.complex128)
    coeffs = a, b, c, e
    for case in range(count):
        buf[:] = h[case]
        k = K[case]
        angle = angles[case]
        delta = det[case]
        edges = None
        batched = large_array
        if large_array and m >= 10 and np.count_nonzero(k) <= k.size * 0.05:
            from scipy.sparse import csr_matrix
            csr = csr_matrix(k)
            edges = (csr.indptr, csr.indices)
            batched = False
        if batched:
            # The optimized BLAS backend handles receiver rows together.
            matrix = k * np.exp(-1j * angle)
            block = block_size
        else:
            work = m * m if edges is None else max(m, len(edges[1]))
            block = steps if bar is None else min(4096, max(1, 16_000_000 // work))
        start = 0
        while start < steps:
            fields = None
            if batched and start == 0:
                # History outputs use a different delay convention from ABM4.
                stop = L - 4
            else:
                stop = min(start + block, steps)
                if batched:
                    _source_fields(start, stop, buf, kl, coeffs, roots, phases, source, maxima)
                    fields = (matrix.dot(source[:stop-start].T), maxima)
            _advance(start, stop, buf, F, k, angle, delta, ramp, par, dt, kl, every,
                     skip, coeffs, guess, temp, r, ph, A, B, Y[case], Z[case],
                     fields, roots, phases, edges, corrections, floor_photons, schedule)
            if bar is not None:
                bar.update(stop - start)
            start = stop
        if final_history is not None:
            # Chronological full-resolution delay buffer for continuation tests.
            final_history[case] = np.roll(buf, -(steps % L), axis=0).T
    return Y, Z


_PHASE_MODELS = {"standard_lk": 0, "ma_2019": 1, "chumley_2026": 2}


def supports(n, history, max_iter):
    """Only take the fast path when it implements the requested equations."""
    cases, width, length = history.shape
    m = n["kappa"].shape[-1]
    steps = n["steps"]
    noise = n["noise_amplitude"]
    if not (cases and m and width == 3*m and length == 2*n["delay_steps"]
            and steps > length and n["delay_steps"] >= 4
            and abs(n["tau"]/n["dt"] - n["delay_steps"]) < 1
            and n.get("delay_interp") in (None, "linear", "lagrange4")
            and n.get("phase_model", "chumley_2026") in _PHASE_MODELS
            and (noise is None or (np.isscalar(noise) and noise == 0))
            and not n.get("injection") and n["self_feedback"] == 0
            and isinstance(max_iter, (int, np.integer)) and max_iter >= 1):
        return False
    if any(key not in n for key in ("T","s","p","beta_n","beta_const","alpha","coupling","nbar","delta_p")):
        return False
    # The reference convergence test takes a single max over all cases.
    if cases > 1 and max_iter > 1:
        return False
    if any(np.ndim(n[key]) for key in ("T","s","p","beta_n","beta_const","alpha","coupling","nbar")):
        return False
    k = n["kappa"]
    if k.shape not in ((m,m), (cases,m,m)) and not (
            k.ndim == 3 and k.shape[1:] == (m,m) and len(k) >= steps):
        return False
    if np.shape(n["phi_p"]) not in ((), (m,m), (cases,m,m)):
        return False
    if np.shape(n["delta_p"]) not in ((), (m,), (1,m), (cases,m)):
        return False
    ramp = n.get("kappa_ramp")
    return ramp is None or np.ndim(ramp) == 0 or (np.ndim(ramp) == 1 and len(ramp) >= steps)


def solve_nd(n, history, *, max_iter, every, progress=False, message=None,
             large_array=False, final_history=None):
    """Compute raw float64 outputs after validation by supports()."""
    cases, width, _ = history.shape
    m = width // 3
    steps = n["steps"]
    k = np.asarray(n["kappa"], dtype=float)
    schedule = None
    # A time grid can include the endpoint beyond the last integrated sample.
    # Match f_nd's precedence when the case and time axes are ambiguous.
    if k.ndim == 3 and (len(k) != cases or (
            len(k) == steps and not n.get("kappa_case_dependent"))):
        schedule, k = k[:steps], k[0]
        large_array = False
    def broadcast(a, shape):
        return np.ascontiguousarray(np.broadcast_to(a, shape), dtype=float)
    ramp = n.get("kappa_ramp")
    if ramp is None:
        ramp = 1.
    ramp = np.asarray(ramp, dtype=float)
    ramp = np.broadcast_to(ramp, (steps,)) if ramp.ndim == 0 else ramp[:steps]
    params = tuple(float(n[key]) for key in ("T","s","p","beta_n","beta_const","alpha"))
    params += (max(0., float(n["coupling"])), float(n["nbar"]),
               float(_PHASE_MODELS[n.get("phase_model", "chumley_2026")]))
    args = (np.ascontiguousarray(history.transpose(0,2,1), dtype=float),
            broadcast(k, (cases,m,m)), broadcast(n["phi_p"], (cases,m,m)),
            broadcast(n["delta_p"], (cases,m)), ramp, params,
            n["dt"], n["tau"]/n["dt"], every, True)
    bar = None
    if progress:
        from tqdm.auto import tqdm
        bar = tqdm(total=cases*steps, desc="Integrating ABM4" if message is None else f"Integrating {message}",
                   unit="step", unit_scale=True, miniters=1)
    try:
        y, z = integrate(*args, bar=bar, large_array=large_array, final_history=final_history,
                         corrections=max_iter, floor_photons=n["noise_amplitude"] is not None,
                         interpolation=n.get("delay_interp"), schedule=schedule)
    finally:
        if bar is not None:
            bar.close()
    return (np.arange(0,steps,every)*n["dt"]*n["tau_p"],
            np.ascontiguousarray(y.transpose(0,2,1)), np.ascontiguousarray(z.transpose(0,2,1)))
