function _ess_fft!(a::Vector{ComplexF64}, inverse::Bool)
    n = length(a)
    j = 1
    @inbounds for i in 1:n
        if i < j
            a[i], a[j] = a[j], a[i]
        end
        m = n >> 1
        while m >= 1 && j > m
            j -= m
            m >>= 1
        end
        j += m
    end
    len = 2
    @inbounds while len <= n
        ang = (inverse ? 2.0 : -2.0) * pi / len
        wlen = ComplexF64(cos(ang), sin(ang))
        half = len >> 1
        for start in 1:len:n
            w = ComplexF64(1.0, 0.0)
            for k in 0:half-1
                u = a[start + k]
                v = a[start + k + half] * w
                a[start + k] = u + v
                a[start + k + half] = u - v
                w *= wlen
            end
        end
        len <<= 1
    end
    if inverse
        invn = 1.0 / n
        @inbounds for i in 1:n
            a[i] *= invn
        end
    end
    return a
end

function _ess_autocorrelation_fft(samples::AbstractVector{<:Real})
    n = length(samples)
    mu = 0.0
    @inbounds for x in samples
        mu += Float64(x)
    end
    mu /= n
    M = nextpow(2, 2n)
    a = zeros(ComplexF64, M)
    @inbounds for i in 1:n
        a[i] = ComplexF64(Float64(samples[i]) - mu, 0.0)
    end
    _ess_fft!(a, false)
    @inbounds for i in 1:M
        a[i] = ComplexF64(abs2(a[i]), 0.0)
    end
    _ess_fft!(a, true)
    s0 = real(a[1])
    rho = Vector{Float64}(undef, n)
    @inbounds for k in 0:n-1
        rho[k+1] = real(a[k+1]) / s0
    end
    return rho
end

"""
    ess_diagnostic(samples; rel_tol=1e-12)

Compute Geyer's initial positive sequence ESS estimate using an FFT-based
autocorrelation over all lags up to the sample length.  Pair sums
`rho[2m] + rho[2m+1]` are accumulated until the first non-positive pair or the
end of the available lags.  Constant or numerically stuck traces and invalid
denominators are flagged as non-diagnostic (`valid=false`, `ess=NaN`) rather
than returning the sample length.  The returned named tuple records the
truncation lag and whether the positive sequence reached the available-lag cap.
"""
function ess_diagnostic(samples::AbstractVector{<:Real}; rel_tol=1e-12)
    n = length(samples)
    if n < 2
        return (ess=NaN, tau=NaN, valid=false, reason=:too_short,
            pairs_used=0, truncated_at=0, max_lag=max(n-1, 0), hit_cap=false)
    end
    minv = Float64(first(samples))
    maxv = minv
    finite = true
    @inbounds for x in samples
        xf = Float64(x)
        if !isfinite(xf)
            finite = false
            break
        end
        minv = min(minv, xf)
        maxv = max(maxv, xf)
    end
    if !finite
        return (ess=NaN, tau=NaN, valid=false, reason=:nonfinite,
            pairs_used=0, truncated_at=0, max_lag=n-1, hit_cap=false)
    end
    scale = max(1.0, abs(minv), abs(maxv))
    if maxv - minv <= rel_tol * scale
        return (ess=NaN, tau=NaN, valid=false, reason=:constant,
            pairs_used=0, truncated_at=0, max_lag=n-1, hit_cap=false)
    end
    rho = _ess_autocorrelation_fft(samples)
    max_pairs = n ÷ 2
    pair_sum = 0.0
    pairs_used = 0
    hit_cap = true
    @inbounds for m in 0:max_pairs-1
        gamma_m = rho[2m + 1] + rho[2m + 2]
        if !(gamma_m > 0.0)
            hit_cap = false
            break
        end
        pair_sum += gamma_m
        pairs_used += 1
    end
    tau = -1.0 + 2.0 * pair_sum
    truncated_at = pairs_used == 0 ? 0 : 2 * pairs_used - 1
    if !isfinite(tau) || tau <= 1e-12
        reason = pairs_used == 0 ? :negative_initial_pair : :invalid_tau
        return (ess=NaN, tau=tau, valid=false, reason=reason,
            pairs_used=pairs_used, truncated_at=truncated_at, max_lag=n-1,
            hit_cap=hit_cap)
    end
    ess = n / tau
    return (ess=ess, tau=tau, valid=true, reason=:ok,
        pairs_used=pairs_used, truncated_at=truncated_at, max_lag=n-1,
        hit_cap=hit_cap)
end

function compute_ess_matrix_diagnostic(samples::AbstractMatrix{<:Real}; rel_tol=1e-12)
    # Rows are coordinates and columns are iterations.
    diags = [ess_diagnostic(view(samples, i, :); rel_tol=rel_tol)
             for i in 1:size(samples, 1)]
    active = [d for d in diags if d.reason != :constant]
    n_fixed = length(diags) - length(active)
    if isempty(active)
        return (ess=NaN, tau=NaN, valid=false, reason=:all_fixed,
            n_active=0, n_fixed=n_fixed, diagnostics=diags)
    end
    if any(d -> !d.valid, active)
        return (ess=NaN, tau=NaN, valid=false, reason=:non_diagnostic_active,
            n_active=length(active), n_fixed=n_fixed, diagnostics=diags)
    end
    ess = sum(d.ess for d in active) / length(active)
    tau = sum(d.tau for d in active) / length(active)
    return (ess=ess, tau=tau, valid=true, reason=:ok,
        n_active=length(active), n_fixed=n_fixed, diagnostics=diags)
end

compute_ess_geyer(samples::AbstractVector{<:Real}; kwargs...) =
    ess_diagnostic(samples; kwargs...).ess

compute_ess_geyer(samples::AbstractMatrix{<:Real}; kwargs...) =
    compute_ess_matrix_diagnostic(samples; kwargs...).ess

function mul_left_safe!(mats, A)
    isempty(mats) && return mats
    tmp = similar(mats[1])
    for M in mats
        mul!(tmp, A, M)
        copyto!(M, tmp)
    end
    return mats
end
