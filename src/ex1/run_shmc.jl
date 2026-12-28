using LinearAlgebra, Random, Statistics, StatsBase
using JLD2, TOML, Printf

include(joinpath(@__DIR__, "..", "utils", "utils.jl"))
include(joinpath(@__DIR__, "..", "impl", "seq_manifold_hmc.jl"))
include(joinpath(@__DIR__, "model.jl"))
include(joinpath(@__DIR__, "shmc_model.jl"))

include(joinpath(@__DIR__, "..", "utils", "cli_utils.jl"))
pos_args, _overrides = parse_cli()
s(i, d="") = length(pos_args) >= i ? pos_args[i] : d

mkpath(joinpath(@__DIR__, "data"))
config = TOML.parsefile(joinpath(@__DIR__, "config.toml"))
apply_overrides!(config, _overrides)
n = config["model"]["n"]
sc = get(config, "shmc", Dict{String,Any}())
sm = config["smcmc"]
niter = Int(get(sc, "niter", sm["niter"]))
nprev = Int(get(sc, "nprev", sm["nprev"]))
warmup = Int(get(sc, "warmup", sm["warmup"]))
stepsize = Float64(get(sc, "stepsize", 0.35))
n_leapfrog = Int(get(sc, "n_leapfrog", 10))
target_accept = Float64(get(sc, "target_accept", 0.8))
mix_prob = Float64(get(sc, "mix_prob", sm["mix_prob"]))
adapt_rate = Float64(get(sc, "adapt_rate", 0.05))
seed = Int(get(sc, "seed", config["rng"]["seed"]))

f = joinpath(@__DIR__, "data", "data$(s(1)).jld2")
isfile(f) || error("data$(s(1)).jld2 not found in data/ — run generate.jl first")
data = load(f)
y_obs_mat = data["y_obs"]
t = size(y_obs_mat, 2)
y_obs = [y_obs_mat[:, k] for k in 1:t]
x_init = data["x0"]
A = shmc_constraint_matrix_ex1(n)

t0 = time_ns()
res = seq_manifold_hmc(x_init, y_obs, A, log_transition,
    shmc_log_transition_grad_ex1, niter, nprev;
    stepsize=stepsize, warmup=warmup, n_leapfrog=n_leapfrog,
    target_accept=target_accept, mix_prob=mix_prob, adapt_rate=adapt_rate,
    seed=seed, store_step_times=true)
trace_seq, n_acc_hmc, n_acc_idx, step_times = res
elapsed = (time_ns() - t0) / 1e9

p_out = s(2, "")
save(joinpath(@__DIR__, "data", "shmc$(p_out).jld2"),
    "trace_seq", trace_seq,
    "n_acc_hmc_seq", n_acc_hmc,
    "n_acc_idx_seq", n_acc_idx,
    "niter", niter,
    "nprev", nprev,
    "stepsize", stepsize,
    "step_times", step_times,
    "elapsed", elapsed)
report_save(joinpath("data", "shmc$(p_out).jld2"))

for k in 1:t
    log_detail(@sprintf("k=%2d: hmc_acc=%.3f idx_acc=%.3f",
        k, n_acc_hmc[k]/niter, n_acc_idx[k]/niter))
end

report("shmc", joinpath("data", "shmc$(p_out).jld2"),
    n=n, t=t, niter=niter, nprev=nprev,
    time=round(elapsed, digits=2),
    acc_hmc=round(mean(n_acc_hmc)/niter, digits=3),
    acc_idx=round(mean(n_acc_idx)/niter, digits=3))
