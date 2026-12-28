module TestSHMCEx1

using LinearAlgebra, Random, Statistics, Test, ForwardDiff

const SRC = joinpath(@__DIR__, "..")
include(joinpath(SRC, "impl", "seq_manifold_hmc.jl"))
include(joinpath(SRC, "ex1", "model.jl"))
include(joinpath(SRC, "ex1", "shmc_model.jl"))

@testset "Unit: ex1 SHMC model callbacks" begin
    n = 5
    A = shmc_constraint_matrix_ex1(n)
    Q = linear_manifold_basis(A)
    @test size(Q) == (n, n - 1)
    @test maximum(abs, A * Q) < 1e-12
    @test maximum(abs, Q' * Q - I(n - 1)) < 1e-12

    x = randn(n)
    xp = randn(n)
    lp, g = shmc_log_transition_grad_ex1(x, xp)
    @test lp ≈ log_transition(x, xp)
    gfd = ForwardDiff.gradient(xx -> log_transition(xx, xp), x)
    @test g ≈ gfd atol = 1e-8
end

@testset "Unit: ex1 SHMC short chain" begin
    n = 6
    A = shmc_constraint_matrix_ex1(n)
    y_seq = [[2.0], [1.5]]
    x_init = zeros(n)
    res = seq_manifold_hmc(x_init, y_seq, A, log_transition,
        shmc_log_transition_grad_ex1, 40, 10;
        stepsize=0.35, warmup=20, n_leapfrog=5, target_accept=0.8,
        seed=42, store_step_times=true)
    trace_seq, n_acc_hmc, n_acc_idx, step_times = res
    @test length(trace_seq) == 2
    @test length(step_times) == 2
    for k in 1:2
        tr = trace_seq[k]
        @test size(tr) == (n, 40)
        @test all(isfinite, tr)
        @test all(abs.(vec(sum(tr, dims=1)) .- y_seq[k][1]) .< 1e-8)
        @test 0 <= n_acc_hmc[k] <= 40
        @test 0 <= n_acc_idx[k] <= 40
    end

    res2 = seq_manifold_hmc(x_init, y_seq, A, log_transition,
        shmc_log_transition_grad_ex1, 40, 10;
        stepsize=0.35, warmup=20, n_leapfrog=5, target_accept=0.8,
        seed=42)
    @test res2[1] == trace_seq
end

end

module TestSHMCEx3

using LinearAlgebra, Random, Statistics, Test, ForwardDiff

const SRC = joinpath(@__DIR__, "..")
include(joinpath(SRC, "impl", "seq_manifold_hmc.jl"))
include(joinpath(SRC, "ex3", "model.jl"))
include(joinpath(SRC, "ex3", "shmc_model.jl"))

@testset "Unit: ex3 SHMC model callbacks" begin
    A = shmc_constraint_matrix_ex3()
    @test size(A) == (1, 2)
    Q = linear_manifold_basis(A)
    @test size(Q) == (2, 1)
    @test maximum(abs, A * Q) < 1e-12
    @test maximum(abs, Q' * Q - I(1)) < 1e-12

    x = randn(2)
    xp = randn(2)
    lp, g = shmc_log_transition_grad_ex3(x, xp)
    @test lp ≈ log_transition(x, xp) atol = 1e-10
    gfd = ForwardDiff.gradient(xx -> log_transition(xx, xp), x)
    @test g ≈ gfd atol = 1e-6
end

@testset "Unit: ex3 SHMC short chain" begin
    A = shmc_constraint_matrix_ex3()
    y_seq = [[0.1], [0.2]]
    x_init = zeros(2)
    res = seq_manifold_hmc(x_init, y_seq, A, log_transition,
        shmc_log_transition_grad_ex3, 30, 10;
        stepsize=0.1, warmup=10, n_leapfrog=5, target_accept=0.9,
        seed=42, store_step_times=true)
    trace_seq, n_acc_hmc, n_acc_idx, step_times = res
    @test length(trace_seq) == 2
    @test length(step_times) == 2
    for k in 1:2
        tr = trace_seq[k]
        @test size(tr) == (2, 30)
        @test all(isfinite, tr)
        @test all(abs.(tr[1, :] .- y_seq[k][1]) .< 1e-10)
        @test 0 <= n_acc_hmc[k] <= 30
        @test 0 <= n_acc_idx[k] <= 30
    end
end

end
