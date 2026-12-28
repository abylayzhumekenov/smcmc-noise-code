using LinearAlgebra, Random

# Backup sequential manifold HMC kernel for linear observation constraints.
# Targets the same SMCMC auxiliary target as seq_manifold_mcmc, updating the
# current state with constrained HMC and the ancestor indices with a symmetric
# Metropolis--Hastings move.

function linear_manifold_basis(A::AbstractMatrix)
    Q = Matrix(nullspace(A))
    return Q
end

function shmc_logsumexp(vals::AbstractVector)
    m = maximum(vals)
    return m + log(sum(exp.(vals .- m)))
end

function shmc_target_logp_grad(z::AbstractVector, v0::AbstractVector,
    Q::AbstractMatrix, prev_sel, log_transition_grad)
    x = v0 .+ Q * z
    s = size(prev_sel, 2)
    vals = Vector{Float64}(undef, s)
    grads = Vector{Vector{Float64}}(undef, s)
    @inbounds for r in 1:s
        lp, gx = log_transition_grad(x, view(prev_sel, :, r))
        vals[r] = lp
        grads[r] = gx
    end
    m = maximum(vals)
    wsum = 0.0
    gx_accum = zeros(Float64, length(x))
    @inbounds for r in 1:s
        w = exp(vals[r] - m)
        wsum += w
        @. gx_accum += w * grads[r]
    end
    @. gx_accum /= wsum
    gz = Q' * gx_accum
    return m + log(wsum), gz
end

function shmc_log_target_index(x::AbstractVector, prev_trace::AbstractMatrix,
    j::AbstractVector, log_transition)
    vals = Vector{Float64}(undef, length(j))
    @inbounds for r in eachindex(j)
        vals[r] = log_transition(x, view(prev_trace, :, j[r]))
    end
    return shmc_logsumexp(vals)
end

function shmc_propose_indices(j::AbstractVector, N::Int, s::Int, mix_prob::Real, rng)
    if rand(rng) < mix_prob
        return rand(rng, 1:N, s)
    else
        return mod1.(j .+ rand(rng, -1:1, s), N)
    end
end

function shmc_hmc_transition!(z::AbstractVector, target, eps::Real, L::Int, rng)
    d = length(z)
    z0 = copy(z)
    p = randn(rng, d)
    logp0, grad0 = target(z)
    H0 = -logp0 + 0.5 * dot(p, p)
    logp1, grad1 = logp0, grad0
    @inbounds for _ in 1:L
        for i in 1:d
            p[i] += 0.5 * eps * grad1[i]
        end
        for i in 1:d
            z[i] += eps * p[i]
        end
        logp1, grad1 = target(z)
        for i in 1:d
            p[i] += 0.5 * eps * grad1[i]
        end
    end
    H1 = -logp1 + 0.5 * dot(p, p)
    log_alpha = H0 - H1
    alpha = isfinite(log_alpha) ? exp(min(0.0, log_alpha)) : 0.0
    accepted = isfinite(log_alpha) && log(rand(rng)) < log_alpha
    if !accepted
        copyto!(z, z0)
        return false, alpha
    end
    return true, alpha
end

"""
    seq_manifold_hmc(x_init, y_seq, A, log_transition, log_transition_grad,
        niter, nprev; ...)

Backup sequential manifold HMC implementation for affine constraints `A x = y_k`.
The current state is updated by constrained HMC in tangent coordinates of `A`
and the ancestor tuple by a symmetric Metropolis--Hastings index move.
`log_transition_grad(x, xp)` must return `(log_transition(x, xp), grad_x)`.
"""
function seq_manifold_hmc(x_init::AbstractVector, y_seq, A::AbstractMatrix,
    log_transition, log_transition_grad, niter::Int, nprev::Int;
    stepsize=0.35, warmup=500, n_leapfrog=10, target_accept=0.8,
    mix_prob=0.2, adapt_rate=0.05, eps_min=1e-4, eps_max=1.0,
    seed::Int=42, store_step_times=false)

    n = length(x_init)
    t = length(y_seq)
    m = length(y_seq[1])
    size(A) == (m, n) || error("seq_manifold_hmc: constraint matrix size mismatch")
    Q = linear_manifold_basis(A)
    size(Q, 1) == n || error("seq_manifold_hmc: invalid tangent basis")
    AA = cholesky(Symmetric(A * A'))

    prev_trace = repeat(x_init, 1, niter)
    trace_seq = [zeros(Float64, n, niter) for _ in 1:t]
    n_acc_hmc = zeros(Int, t)
    n_acc_idx = zeros(Int, t)
    step_times = store_step_times ? zeros(Float64, t) : Float64[]
    rng = MersenneTwister(seed)
    d_z = size(Q, 2)

    for k in 1:t
        t_start = store_step_times ? time_ns() : UInt64(0)
        v0 = A' * (AA \ y_seq[k])

        if k == 1
            z = Q' * (x_init - v0) + 1e-6 .* randn(rng, d_z)
        else
            x_mean = vec(mean(prev_trace, dims=2))
            z = Q' * (x_mean - v0) + 1e-6 .* randn(rng, d_z)
        end
        j = rand(rng, 1:niter, nprev)

        # Warmup adapts the HMC step size and is discarded.
        log_eps = log(stepsize)
        for w in 1:warmup
            prev_sel = view(prev_trace, :, j)
            target = zz -> shmc_target_logp_grad(zz, v0, Q, prev_sel,
                log_transition_grad)
            _, alpha = shmc_hmc_transition!(z, target, exp(log_eps),
                n_leapfrog, rng)
            j_new = shmc_propose_indices(j, niter, nprev, mix_prob, rng)
            xcur = v0 .+ Q * z
            l_old = shmc_log_target_index(xcur, prev_trace, j, log_transition)
            l_new = shmc_log_target_index(xcur, prev_trace, j_new,
                log_transition)
            if log(rand(rng)) < l_new - l_old
                j = j_new
            end
            log_eps += adapt_rate * (alpha - target_accept)
            log_eps = clamp(log_eps, log(eps_min), log(eps_max))
        end
        eps = exp(log_eps)

        for i in 1:niter
            prev_sel = view(prev_trace, :, j)
            target = zz -> shmc_target_logp_grad(zz, v0, Q, prev_sel,
                log_transition_grad)
            acc, _ = shmc_hmc_transition!(z, target, eps, n_leapfrog, rng)
            n_acc_hmc[k] += acc ? 1 : 0

            j_new = shmc_propose_indices(j, niter, nprev, mix_prob, rng)
            xcur = v0 .+ Q * z
            l_old = shmc_log_target_index(xcur, prev_trace, j, log_transition)
            l_new = shmc_log_target_index(xcur, prev_trace, j_new,
                log_transition)
            if log(rand(rng)) < l_new - l_old
                j = j_new
                n_acc_idx[k] += 1
            end

            trace_seq[k][:, i] .= v0 .+ Q * z
        end

        prev_trace = trace_seq[k]
        if store_step_times
            step_times[k] = (time_ns() - t_start) / 1e9
        end
    end

    if store_step_times
        return trace_seq, n_acc_hmc, n_acc_idx, step_times
    end
    return trace_seq, n_acc_hmc, n_acc_idx
end
