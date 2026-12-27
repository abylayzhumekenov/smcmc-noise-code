function compute_ess_geyer(samples)
    n = length(samples)
    n < 2 && return Float64(n)
    ac = autocor(samples)
    # Geyer's initial positive sequence estimator: group consecutive
    # autocorrelations into pairs Gamma_m = rho_{2m} + rho_{2m+1} and
    # truncate before the first non-positive pair.
    pair_sum = 0.0
    m = 0
    while 2m + 2 <= length(ac)
        gamma_m = ac[2m + 1] + ac[2m + 2]
        gamma_m > 0 || break
        pair_sum += gamma_m
        m += 1
    end
    denom = -1 + 2 * pair_sum
    if !isfinite(denom) || denom <= 0
        return Float64(n)
    end
    return Float64(n / denom)
end

function mul_left_safe!(mats, A)
    isempty(mats) && return mats
    tmp = similar(mats[1])
    for M in mats
        mul!(tmp, A, M)
        copyto!(M, tmp)
    end
    return mats
end
