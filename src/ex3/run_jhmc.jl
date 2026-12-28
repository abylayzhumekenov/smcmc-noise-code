using LinearAlgebra, Random, Distributions, Statistics, StatsBase
using JLD2, TOML, Printf

BLAS.set_num_threads(1)

include(joinpath(@__DIR__, "..", "utils", "utils.jl"))
include(joinpath(@__DIR__, "..", "impl", "constrained_hmc.jl"))
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "constrained_hmc.jl"))

include(joinpath(@__DIR__, "..", "utils", "cli_utils.jl"))
pos_args, _overrides = parse_cli()
s(i, d="") = length(pos_args) >= i ? pos_args[i] : d

mkpath(joinpath(@__DIR__, "data"))
config = TOML.parsefile(joinpath(@__DIR__, "config.toml"))
apply_overrides!(config, _overrides)
jc = config["jhmc"]
niter = Int(jc["niter"])
n_warmup = Int(jc["warmup"])
stepsize = Float64(jc["stepsize"])
n_leapfrog = Int(jc["n_leapfrog"])
ks = Int.(jc["ks"])
seed = Int(config["rng"]["seed"])

f = joinpath(@__DIR__, "data", "data$(s(1)).jld2")
isfile(f) || error("data$(s(1)).jld2 not found in data/ — run generate.jl first")
data = load(f)
y_all = vec(data["y_obs"])
t = length(y_all)
maximum(ks) <= t || error("jhmc ks exceed available observations t=$t")

trace_seq = Vector{Matrix{Float64}}(undef, length(ks))
accept = zeros(Float64, length(ks))
wall_time = zeros(Float64, length(ks))
n_fail = zeros(Int, length(ks))

report("jhmc", joinpath("data", "jhmc$(s(2, "")).jld2"),
    ks=join(ks, ","), n=config["model"]["n"], niter=niter, warmup=n_warmup)

for (idx, k) in enumerate(ks)
    y = y_all[1:k]
    problem = build_fhn_hmc_problem(y, k)
    t0 = time_ns()
    res = run_constrained_hmc(problem;
        niter=niter, n_warmup=n_warmup, n_leapfrog=n_leapfrog,
        stepsize=stepsize, seed=seed)
    elapsed = (time_ns() - t0) / 1e9
    trace_seq[idx] = res.samples
    accept[idx] = res.accept
    wall_time[idx] = elapsed
    n_fail[idx] = res.n_fail
    report_row(@sprintf("k=%3d: acc=%.3f nfail=%d time=%.2fs",
        k, res.accept, res.n_fail, elapsed))
end

p_out = s(2, "")
save(joinpath(@__DIR__, "data", "jhmc$(p_out).jld2"),
    "trace_seq", trace_seq,
    "ks", ks,
    "niter", niter,
    "accept", accept,
    "wall_time", wall_time,
    "n_fail", n_fail)
report_save(joinpath("data", "jhmc$(p_out).jld2"))
report("jhmc", joinpath("data", "jhmc$(p_out).jld2"),
    total=round(sum(wall_time), digits=2), avg=round(mean(wall_time), digits=2))
