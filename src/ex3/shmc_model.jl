# SHMC model callbacks for the ex3 FitzHugh--Nagumo model.
# Expects src/ex3/model.jl to be included first.

shmc_constraint_matrix_ex3() = [1.0 0.0]

function shmc_log_transition_grad_ex3(x::AbstractVector, xp::AbstractVector)
    xp1 = xp[1]
    xp2 = xp[2]

    a1 = (xp1 - xp1^3 - xp2) / FHN_EPS
    a2 = FHN_GAMMA * xp1 - xp2 + FHN_BETA

    da11 = (1.0 - 3.0 * xp1^2) / FHN_EPS
    da12 = -1.0 / FHN_EPS
    da21 = FHN_GAMMA
    da22 = -1.0

    mu1 = xp1 + FHN_DELTA * a1 + FHN_DELTA^2 / 2 * (da11 * a1 + da12 * a2)
    mu2 = xp2 + FHN_DELTA * a2 + FHN_DELTA^2 / 2 * (da21 * a1 + da22 * a2)

    sigma2 = FHN_SIGMA^2
    s = FHN_DELTA^2 / 2 * sigma2
    s3 = FHN_DELTA^3 / 3 * sigma2

    s11 = s3 * da12 * da12
    s12 = s * da12 + s3 * da12 * da22
    s21 = s12
    s22 = FHN_DELTA * sigma2 + 2 * s * da22 + s3 * da22 * da22

    r1 = x[1] - mu1
    r2 = x[2] - mu2
    det = s11 * s22 - s12 * s21
    sol1 = (s22 * r1 - s12 * r2) / det
    sol2 = (s11 * r2 - s12 * r1) / det
    lp = -0.5 * (log(det) + r1 * sol1 + r2 * sol2)
    return lp, [-sol1, -sol2]
end
