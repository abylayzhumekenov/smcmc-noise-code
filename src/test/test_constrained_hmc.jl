module TestConstrainedHMC

using LinearAlgebra, Random, Statistics, Test, ForwardDiff

SRC = joinpath(@__DIR__, "..")
include(joinpath(SRC, "impl", "constrained_hmc.jl"))
include(joinpath(SRC, "ex3", "model.jl"))
include(joinpath(SRC, "ex3", "constrained_hmc.jl"))

@testset "Unit: FHN constrained HMC model" begin
    x1, x2 = randn(2)
    v1, v2 = randn(2)
    step = fhn_step_value(x1, x2, v1, v2)
    @test collect(step) ≈ forward([x1, x2], [v1, v2]) atol = 1e-12

    _, _, A11, A12, A21, A22, B11, B12, B21, B22 =
        fhn_step_jacobians(x1, x2, v1, v2)
    A = [A11 A12; A21 A22]
    B = [B11 B12; B21 B22]
    f_x(x) = collect(fhn_step_value(x[1], x[2], v1, v2))
    f_v(v) = collect(fhn_step_value(x1, x2, v[1], v[2]))
    @test A ≈ ForwardDiff.jacobian(f_x, [x1, x2]) atol = 1e-8
    @test B ≈ ForwardDiff.jacobian(f_v, [v1, v2]) atol = 1e-8

    K = 4
    y = randn(K)
    rng = MersenneTwister(42)
    q = fhn_initial_q(y, K, rng)
    @test maximum(abs, fhn_constr(q, y)) < 1e-12
    @test fhn_reconstruct(q, K)[1] ≈ y[K]

    J = fhn_jacobian(q, K)
    Jfd = ForwardDiff.jacobian(z -> fhn_constr(z, y), q)
    @test J ≈ Jfd atol = 1e-8

    # The log-det Gram correction is constant on the FHN constraint manifold.
    q2 = fhn_initial_q(y, K, MersenneTwister(43))
    @test fhn_h1(q, K) ≈ fhn_h1(q2, K) atol = 1e-9
end

@testset "Unit: constrained HMC step and short chain" begin
    K = 3
    y = randn(K)
    problem = build_fhn_hmc_problem(y, K)
    rng = MersenneTwister(7)
    q = problem.initial(rng)
    p = zeros(problem.n)
    J = problem.jac(q)
    C = gram_cholesky(J)
    randn!(rng, p)
    project_onto_cotangent!(p, J, C)
    @test maximum(abs, J * p) < 1e-10

    H0 = 0.5 * dot(q, q) + 0.5 * dot(p, p)
    ok, _, J2, C2 = constrained_step!(q, p, 0.2, J, C,
        problem.constr, problem.jac)
    @test ok
    @test maximum(abs, problem.constr(q)) < 1e-8
    @test maximum(abs, J2 * p) < 1e-8
    H1 = 0.5 * dot(q, q) + 0.5 * dot(p, p)
    @test abs(H1 - H0) < 1e-8

    res = run_constrained_hmc(problem;
        niter=20, n_warmup=10, n_leapfrog=5, stepsize=0.2, seed=42)
    @test size(res.samples) == (2, 20)
    @test all(isfinite, res.samples)
    @test all(abs.(res.samples[1, :] .- y[K]) .< 1e-8)
    @test res.n_fail == 0
    @test res.accept > 0.9

    res2 = run_constrained_hmc(problem;
        niter=20, n_warmup=10, n_leapfrog=5, stepsize=0.2, seed=42)
    @test res.samples == res2.samples
end

end
