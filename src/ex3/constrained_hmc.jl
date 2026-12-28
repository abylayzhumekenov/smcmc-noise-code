using LinearAlgebra, Random

# FHN constrained-HMC helpers. Expects `src/ex3/model.jl` to be included
# first, so that the FHN constants are defined.

@inline function fhn_step_value(x1, x2, v1, v2)
    a1 = (x1 - x1^3 - x2) / FHN_EPS
    a2 = FHN_GAMMA * x1 - x2 + FHN_BETA
    da11 = (1 - 3 * x1^2) / FHN_EPS
    da12 = -1 / FHN_EPS
    da21 = FHN_GAMMA
    da22 = -1.0
    s = v1 + v2 / sqrt(3.0)
    g1 = FHN_DELTA * a1 + FHN_DELTA^2 / 2 * (da11 * a1 + da12 * a2)
    g2 = FHN_DELTA * a2 + FHN_DELTA^2 / 2 * (da21 * a1 + da22 * a2)
    k1 = FHN_DELTA^1.5 / 2 * da12 * FHN_SIGMA
    k2 = FHN_DELTA^1.5 / 2 * da22 * FHN_SIGMA
    y1 = x1 + g1 + k1 * s
    y2 = x2 + g2 + sqrt(FHN_DELTA) * FHN_SIGMA * v1 + k2 * s
    return y1, y2
end

# Forward step plus A = dF/dx and B = dF/dv evaluated at (x, v).
@inline function fhn_step_jacobians(x1, x2, v1, v2)
    a1 = (x1 - x1^3 - x2) / FHN_EPS
    a2 = FHN_GAMMA * x1 - x2 + FHN_BETA
    da11 = (1 - 3 * x1^2) / FHN_EPS
    da12 = -1 / FHN_EPS
    da21 = FHN_GAMMA
    da22 = -1.0
    da11_x1 = -6 * x1 / FHN_EPS
    c2 = FHN_DELTA^2 / 2
    s = v1 + v2 / sqrt(3.0)
    k1 = FHN_DELTA^1.5 / 2 * da12 * FHN_SIGMA
    k2 = FHN_DELTA^1.5 / 2 * da22 * FHN_SIGMA

    y1 = x1 + FHN_DELTA * a1 + c2 * (da11 * a1 + da12 * a2) + k1 * s
    y2 = x2 + FHN_DELTA * a2 + c2 * (da21 * a1 + da22 * a2) +
         sqrt(FHN_DELTA) * FHN_SIGMA * v1 + k2 * s

    A11 = 1 + FHN_DELTA * da11 + c2 * (da11_x1 * a1 + da11^2 + da12 * da21)
    A12 = FHN_DELTA * da12 + c2 * (da11 * da12 + da12 * da22)
    A21 = FHN_DELTA * da21 + c2 * (da21 * da11 + da22 * da21)
    A22 = 1 + FHN_DELTA * da22 + c2 * (da21 * da12 + da22^2)

    B11 = k1
    B12 = k1 / sqrt(3.0)
    B21 = sqrt(FHN_DELTA) * FHN_SIGMA + k2
    B22 = k2 / sqrt(3.0)
    return y1, y2, A11, A12, A21, A22, B11, B12, B21, B22
end

function fhn_constraint_jacobian(A::AbstractMatrix, B::AbstractMatrix, K::Int)
    J = zeros(Float64, K, 2K)
    @inbounds for l in 1:K
        z11 = B[1, l]; z12 = B[2, l]; z21 = B[3, l]; z22 = B[4, l]
        J[l, 2l-1] = z11
        J[l, 2l] = z12
        for j in (l + 1):K
            t11 = A[1, j] * z11 + A[2, j] * z21
            t12 = A[1, j] * z12 + A[2, j] * z22
            t21 = A[3, j] * z11 + A[4, j] * z21
            t22 = A[3, j] * z12 + A[4, j] * z22
            z11 = t11; z12 = t12; z21 = t21; z22 = t22
            J[j, 2l-1] = z11
            J[j, 2l] = z12
        end
    end
    return J
end

function fhn_constr(q::AbstractVector, y::AbstractVector)
    K = length(y)
    c = Vector{eltype(q)}(undef, K)
    x1 = 0.0
    x2 = 0.0
    @inbounds for j in 1:K
        x1, x2 = fhn_step_value(x1, x2, q[2j-1], q[2j])
        c[j] = x1 - y[j]
    end
    return c
end

function fhn_jacobian(q::AbstractVector, K::Int)
    A = Matrix{Float64}(undef, 4, K)
    B = Matrix{Float64}(undef, 4, K)
    x1 = 0.0
    x2 = 0.0
    @inbounds for j in 1:K
        v1 = q[2j-1]
        v2 = q[2j]
        y1, y2, A11, A12, A21, A22, B11, B12, B21, B22 =
            fhn_step_jacobians(x1, x2, v1, v2)
        A[1, j] = A11; A[2, j] = A12; A[3, j] = A21; A[4, j] = A22
        B[1, j] = B11; B[2, j] = B12; B[3, j] = B21; B[4, j] = B22
        x1 = y1
        x2 = y2
    end
    return fhn_constraint_jacobian(A, B, K)
end

function fhn_h1(q::AbstractVector, K::Int)
    return logdet_sqrt_gram(fhn_jacobian(q, K))
end

# Find a point on the constraint manifold by solving sequentially for v1 given
# random v2 at each observation step.
function fhn_initial_q(y::AbstractVector, K::Int, rng::AbstractRNG)
    q = zeros(Float64, 2K)
    x1 = 0.0
    x2 = 0.0
    @inbounds for j in 1:K
        _, _, _, _, _, _, B11, B12, _, _ =
            fhn_step_jacobians(x1, x2, 0.0, 0.0)
        f1, _ = fhn_step_value(x1, x2, 0.0, 0.0)
        v2 = randn(rng)
        v1 = (y[j] - f1 - B12 * v2) / B11
        q[2j-1] = v1
        q[2j] = v2
        x1, x2 = fhn_step_value(x1, x2, v1, v2)
    end
    return q
end

function fhn_reconstruct(q::AbstractVector, K::Int)
    x1 = 0.0
    x2 = 0.0
    @inbounds for j in 1:K
        x1, x2 = fhn_step_value(x1, x2, q[2j-1], q[2j])
    end
    return [x1, x2]
end

function build_fhn_hmc_problem(y::AbstractVector, K::Int)
    return ConstrainedHMCProblem(
        q -> fhn_constr(q, y),
        q -> fhn_jacobian(q, K),
        rng -> fhn_initial_q(y, K, rng),
        q -> fhn_reconstruct(q, K),
        2K, K)
end
