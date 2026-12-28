using LinearAlgebra, Random, Statistics

"""
    ConstrainedHMCProblem(constr, jac, initial, reconstruct, n, m)

Description of a constrained Hamiltonian Monte Carlo problem on the manifold
`c(q) = 0` in `R^n` with `m` scalar constraints.

The callbacks are expected to satisfy:

- `constr(q)` returns the length-`m` constraint vector `c(q)`.
- `jac(q)` returns the `m × n` constraint Jacobian `∂c(q)/∂q`.
- `initial(rng)` returns an initial point `q` on the constraint manifold.
- `reconstruct(q)` maps a latent state `q` to the recorded output vector.

This is a restricted constrained-HMC implementation for models where the
metric is the identity and the log-determinant Gram correction
`½ log det(jac(q) jac(q)ᵀ)` is constant on the constraint manifold. Under that
condition the target on the manifold is the standard-normal prior restricted to
`c(q) = 0`, and the constrained symplectic rotation/retraction steps suffice.
"""
struct ConstrainedHMCProblem{F,G,I,R}
    constr::F
    jac::G
    initial::I
    reconstruct::R
    n::Int
    m::Int
end

function ConstrainedHMCProblem(constr, jac, initial, reconstruct, n::Integer, m::Integer)
    return ConstrainedHMCProblem(constr, jac, initial, reconstruct, Int(n), Int(m))
end

function gram_cholesky(J::AbstractMatrix)
    return cholesky(Symmetric(J * J'))
end

function logdet_sqrt_gram(J::AbstractMatrix)
    C = gram_cholesky(J)
    return sum(log, diag(C.L))
end

"""
    project_onto_cotangent!(p, J, C)

Project momentum `p` onto the cotangent space orthogonal to the rows of `J`
using the cached Cholesky factor `C` of `J * J'`.
"""
function project_onto_cotangent!(p::AbstractVector, J::AbstractMatrix, C)
    lam = C \ (J * p)
    mul!(p, J', lam, -1.0, 1.0)
    return p
end

# Symmetric quasi-Newton projection onto c(q)=0 using the fixed Jacobian
# subspace at the previous state.
function project_position_qn(q_after::AbstractVector, J_prev::AbstractMatrix, C_prev,
    constr, n::Int;
    constraint_tol=1e-9, position_tol=1e-8, divergence_tol=1e10, max_iters=50)
    q = copy(q_after)
    d = zeros(Float64, n)
    error = -1.0
    norm_delta = Inf
    it = 0
    success = false
    for i in 1:max_iters
        c = constr(q)
        error = maximum(abs, c)
        if isnan(error) || error > divergence_tol
            return q, d, i, error, norm_delta, false
        end
        if error < constraint_tol && norm_delta < position_tol
            success = true
            it = i - 1
            break
        end
        delta_lambda = C_prev \ c
        delta_mu = J_prev' * delta_lambda
        d .+= delta_mu
        q .-= delta_mu
        norm_delta = maximum(abs, delta_mu)
        it = i
    end
    if !success
        c = constr(q)
        error = maximum(abs, c)
        success = error < constraint_tol && norm_delta < position_tol
    end
    return q, d, it, error, norm_delta, success
end

"""
    constrained_step!(q, p, dt, J_prev, C_prev, constr, jac; ...)

Take one constrained rotation/retraction step on the manifold with the
Gaussian-splitting h2 flow. Returns `(ok, nrev, J_new, C_new)`. On failure, `q`
and `p` may have been modified and must be restored from a saved copy.
"""
function constrained_step!(q::AbstractVector, p::AbstractVector, dt::Real,
    J_prev::AbstractMatrix, C_prev, constr, jac;
    constraint_tol=1e-9, position_tol=1e-8, rev_tol=2e-8, do_rev=true)
    n = length(q)
    q_prev = copy(q)
    cdt = cos(dt)
    sdt = sin(dt)
    @inbounds for i in 1:n
        qi = cdt * q[i] + sdt * p[i]
        pi = cdt * p[i] - sdt * q[i]
        q[i] = qi
        p[i] = pi
    end

    q_proj, d, _, _, _, ok = project_position_qn(q, J_prev, C_prev, constr, n;
        constraint_tol=constraint_tol, position_tol=position_tol)
    if !ok
        return false, 1, J_prev, C_prev
    end
    copyto!(q, q_proj)

    fac = cdt / sdt
    @inbounds for i in 1:n
        p[i] -= fac * d[i]
    end

    J_new = jac(q)
    C_new = gram_cholesky(J_new)
    project_onto_cotangent!(p, J_new, C_new)

    if do_rev
        qb = cdt .* q .- sdt .* p
        qb_proj, _, _, _, _, ok2 = project_position_qn(qb, J_new, C_new, constr, n;
            constraint_tol=constraint_tol, position_tol=position_tol)
        if !ok2
            return false, 1, J_new, C_new
        end
        rev_diff = maximum(abs, qb_proj .- q_prev)
        if isnan(rev_diff) || rev_diff > rev_tol
            return false, 1, J_new, C_new
        end
    end
    return true, 0, J_new, C_new
end

"""
    run_constrained_hmc(problem; niter, n_warmup, n_leapfrog, stepsize, seed, ...)

Run fixed-length constrained HMC for `n_warmup + niter` iterations and return
a named tuple with the `d × niter` output trace (after warm-up), mean Metropolis
acceptance probability, failed-step count, and total leapfrog steps.
"""
function run_constrained_hmc(problem::ConstrainedHMCProblem;
    niter::Integer, n_warmup::Integer=250, n_leapfrog::Integer=10,
    stepsize::Real=0.2, seed::Integer=42,
    constraint_tol=1e-9, position_tol=1e-8, rev_tol=2e-8, do_rev=true)
    rng = MersenneTwister(seed)
    q = problem.initial(rng)
    p = zeros(Float64, problem.n)
    J = problem.jac(q)
    C = gram_cholesky(J)

    out = problem.reconstruct(q)
    samples = Matrix{Float64}(undef, length(out), niter)
    accept_probs = zeros(Float64, n_warmup + niter)
    n_fail = 0
    n_steps = 0

    for iter in 1:(n_warmup + niter)
        randn!(rng, p)
        project_onto_cotangent!(p, J, C)
        H0 = 0.5 * dot(q, q) + 0.5 * dot(p, p)
        q0 = copy(q)
        p0 = copy(p)
        ok = true
        Jcur = J
        Ccur = C
        for _ in 1:n_leapfrog
            ok, _, Jcur, Ccur = constrained_step!(q, p, stepsize, Jcur, Ccur,
                problem.constr, problem.jac;
                constraint_tol=constraint_tol, position_tol=position_tol,
                rev_tol=rev_tol, do_rev=do_rev)
            n_steps += 1
            if !ok
                n_fail += 1
                break
            end
        end
        accepted = false
        alpha = 0.0
        if ok
            H1 = 0.5 * dot(q, q) + 0.5 * dot(p, p)
            log_alpha = H0 - H1
            if isfinite(log_alpha)
                alpha = exp(min(0.0, log_alpha))
                accepted = log(rand(rng)) < log_alpha
            end
        end
        if accepted
            J = Jcur
            C = Ccur
        else
            q .= q0
            p .= p0
        end
        accept_probs[iter] = alpha
        if iter > n_warmup
            idx = iter - n_warmup
            samples[:, idx] = problem.reconstruct(q)
        end
    end

    accept = niter > 0 ? mean(accept_probs[(n_warmup + 1):end]) : NaN
    return (samples=samples, accept=accept, n_fail=n_fail, n_steps=n_steps)
end
