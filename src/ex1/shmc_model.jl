# SHMC model callbacks for the ex1 linear Gaussian model.
# Expects src/ex1/model.jl to be included first.

shmc_constraint_matrix_ex1(n::Int) = ones(1, n)

function shmc_log_transition_grad_ex1(x::AbstractVector, xp::AbstractVector)
    r = x .- ALPHA .* xp
    lp = -0.5 / SIGMA^2 * dot(r, r)
    gx = (-1.0 / SIGMA^2) .* r
    return lp, gx
end
