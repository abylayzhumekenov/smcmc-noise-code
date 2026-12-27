using LinearAlgebra, Random, Statistics, Test, Distributions, StatsBase
using ForwardDiff, TOML

SRC = joinpath(@__DIR__, "..")
TOL_JAC = 1e-6
TOL_PROJ = 1e-8
TOL_PROJ_EX3 = 1e-4

include(joinpath(SRC, "utils", "utils.jl"))
include(joinpath(SRC, "impl", "manifold_mcmc_bl.jl"))
include(joinpath(SRC, "impl", "seq_manifold_mcmc.jl"))

function load_and_run(ex, label, body)
    println("\n─── $label — $ex ───")
    include(joinpath(SRC, ex, "model.jl"))
    if ex == "ex0"
        @eval Main SQRT_DELTA = 1.0
    end
    Base.invokelatest(body)
end

@testset "Unit: model functions" begin
    for ex in ["ex0", "ex1", "ex2", "ex3", "ex4"]
        config = TOML.parsefile(joinpath(SRC, ex, "config.toml"))
        n = config["model"]["n"]
        c = config["model"]["m"]

        if ex == "ex0"
            # ex0 has no baseline forward/constr/log_transition;
            # only test that in-place functions don't error.
            load_and_run(ex, "Model functions", () -> begin
                @testset "in-place functions exist" begin
                    z = randn(n + 1); w = randn(n + 1); work = zeros(n + 1)
                    out = zeros(n + 1)
                    forward!(out, z, w, work)
                    @test length(out) == n + 1

                    zp = randn(n + 1)
                    w1 = zeros(n + 1); w2 = zeros(n + 1); ws = zeros(2, 2)
                    lp = log_transition!(z, zp, w1, w2, ws)
                    @test isfinite(lp)

                    # Observation-noise coordinate must be i.i.d.: the
                    # transition log-density cannot depend on previous noise.
                    zp_alt = copy(zp)
                    zp_alt[end] = zp[end] + 3.7
                    lp_alt = log_transition!(z, zp_alt, w1, w2, ws)
                    @test lp ≈ lp_alt
                    expected = -0.5 / SIGMA^2 * sum(abs2, z[1:n] .- ALPHA .* zp[1:n]) -
                               0.5 * z[end]^2
                    @test lp ≈ expected

                    y = randn(c); out_c = zeros(c)
                    constr!(out_c, z, y)
                    @test length(out_c) == c

                    J = zeros(c, n + 1)
                    jacobian_constr!(J, z)
                end
            end)
            continue
        end

        load_and_run(ex, "Model functions", () -> begin
            @testset "forward! ≈ forward" begin
                x = randn(n); w = randn(n); work = zeros(n); out = zeros(n)
                forward!(out, x, w, work)
                @test out ≈ forward(x, w)
            end

            @testset "log_transition! ≈ log_transition" begin
                x = randn(n); xp = randn(n)
                w1 = zeros(n); w2 = zeros(n); ws = zeros(2, 2)
                @test log_transition!(x, xp, w1, w2, ws) ≈ log_transition(x, xp)
            end

            @testset "constr! ≈ constr" begin
                x = randn(n); y = randn(c); out = zeros(c)
                constr!(out, x, y)
                @test out ≈ constr(x, y)
            end

            @testset "jacobian ≈ FD" begin
                x = randn(n); y = randn(c); J = zeros(c, n)
                jacobian_constr!(J, x)
                J_fd = ForwardDiff.jacobian(x_ -> constr(x_, y), x)
                @test J ≈ J_fd atol = TOL_JAC
            end

            if ex == "ex4"
                @testset "preconditioned constraint transform" begin
                    P = build_preconditioner(0.1)
                    y = randn(c)
                    v = randn(n)
                    tmp = zeros(n)
                    cg!(out, vv, yy) = (mul!(tmp, P, vv); constr!(out, tmp, yy))
                    jg!(J, vv) = mul!(J, H_mat, P)
                    @test project_onto_manifold!(v, cg!, jg!, y)
                    X = P * v
                    @test norm(H_mat * X - y, Inf) < TOL_PROJ
                end
            end
        end)
    end
end

@testset "Unit: projection" begin
    for ex in ["ex0", "ex1", "ex2", "ex3", "ex4"]
        tol = ex == "ex3" ? TOL_PROJ_EX3 : TOL_PROJ
        config = TOML.parsefile(joinpath(SRC, ex, "config.toml"))
        n = config["model"]["n"]
        c = config["model"]["m"]
        nd = ex == "ex0" ? n + 1 : n

        load_and_run(ex, "Projection", () -> begin
            @testset "project_onto_manifold!" begin
                x0 = zeros(nd); y = ex == "ex2" ? [abs(randn())] : randn(c)
                x = x0 .+ randn(nd) * 0.1
                ok = project_onto_manifold!(x, constr!, jacobian_constr!, y)
                @test ok
                if isdefined(Main, :constr) && ex != "ex0"
                    @test norm(constr(x, y), Inf) < tol
                end
            end
        end)
    end
end

@testset "Unit: alias-safe left multiplication" begin
    A = randn(4, 4)
    mats = [randn(4, 3) for _ in 1:2]
    ref = [A * M for M in mats]
    mul_left_safe!(mats, A)
    @test all(mats[i] ≈ ref[i] for i in eachindex(mats))
end

# Nonconstant-Jacobian ellipsoid used by the manifold-kernel unit test.
function ellipsoid_constr!(out, x, y)
    out[1] = x[1]^2 + x[2]^2 / 4 + x[3]^2 / 9 - y[1]
    return nothing
end

function ellipsoid_jacobian!(J, x)
    J[1, 1] = 2.0 * x[1]
    J[1, 2] = x[2] / 2.0
    J[1, 3] = 2.0 * x[3] / 9.0
    return nothing
end

ellipsoid_constr(x, y) = (ellipsoid_constr!(zeros(1), x, y); x[1]^2 + x[2]^2 / 4 + x[3]^2 / 9 - y[1])

@testset "Unit: nonconstant Jacobian factor on nonlinear manifold" begin
    y = [1.0]
    Random.seed!(1234)
    successes = 0
    for trial in 1:50
        x = [1.0, 0.0, 0.0] .+ 0.1 .* randn(3)
        @test project_onto_manifold!(x, ellipsoid_constr!, ellipsoid_jacobian!, y)
        pw = ProposeWorkspace(3, 1, ellipsoid_constr!, ellipsoid_jacobian!; rev_tol=1e-8)
        copyto!(pw.proj.y, y)
        @test !linear_constraint!(pw, x)
        yb = zeros(3); xb = copy(x)
        ok, lg, lq = propose_manifold!(yb, xb, 0.05, pw)
        if ok
            successes += 1
            @test abs(ellipsoid_constr(xb, y)) < TOL_PROJ
            @test abs(ellipsoid_constr(yb, y)) < TOL_PROJ
            Jx = zeros(1, 3); Jy = zeros(1, 3)
            ellipsoid_jacobian!(Jx, xb); ellipsoid_jacobian!(Jy, yb)
            @test lg ≈ -0.5 * (log(dot(Jy[1, :], Jy[1, :])) - log(dot(Jx[1, :], Jx[1, :]))) atol=1e-8
            @test isfinite(lq)
        end
    end
    @test successes > 0
end

@testset "Unit: Geyer initial positive sequence ESS" begin
    @test compute_ess_geyer([1.0]) == 1.0
    @test compute_ess_geyer(ones(20)) == 20.0
    @test compute_ess_geyer([1.0, -1.0, 1.0, -1.0, 1.0, -1.0]) == 6.0

    Random.seed!(42)
    samples = randn(2000)
    ess = compute_ess_geyer(samples)
    @test isfinite(ess)
    @test ess > 0

    ar = zeros(2000)
    Random.seed!(42)
    for i in 2:length(ar)
        ar[i] = 0.8 * ar[i-1] + randn()
    end
    ess_ar = compute_ess_geyer(ar)
    @test isfinite(ess_ar)
    @test 0 < ess_ar < length(ar)
end

@testset "Unit: proposal" begin
    for ex in ["ex0", "ex1", "ex2", "ex3", "ex4"]
        config = TOML.parsefile(joinpath(SRC, ex, "config.toml"))
        n = config["model"]["n"]
        c = config["model"]["m"]
        nd = ex == "ex0" ? n + 1 : n
        stepsize = config["smcmc"]["stepsize"]

        load_and_run(ex, "Proposal", () -> begin
            @testset "propose_manifold!" begin
                # sphere (ex2) needs non-zero start and non-negative y
                x0 = ex == "ex2" ? randn(nd) * 2.0 : zeros(nd)
                y = ex == "ex2" ? [abs(randn())] : randn(c)
                project_onto_manifold!(x0, constr!, jacobian_constr!, y)
                pw = ProposeWorkspace(nd, c, constr!, jacobian_constr!)
                copyto!(pw.proj.y, y)
                linear_constraint!(pw, x0)
                yb = zeros(nd); xb = copy(x0)
                ok, lg, lq = propose_manifold!(yb, xb, stepsize, pw)
                # Proposal can fail for sphere (Newton retraction convergence).
                # Only test constraint/logdet when it succeeds.
                if ok
                    if isdefined(Main, :constr) && ex != "ex0"
                        @test norm(constr(yb, y), Inf) < TOL_PROJ
                    end
                    if ex in ["ex1", "ex3"]
                        @test lg ≈ 0.0 atol = 1e-10
                    end
                end
            end
        end)
    end
end
