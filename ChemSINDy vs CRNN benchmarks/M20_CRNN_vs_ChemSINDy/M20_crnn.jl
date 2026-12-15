using OrdinaryDiffEq, Flux, Optim, Random
using Zygote
using ForwardDiff
using LinearAlgebra, Statistics
using Printf
using NPZ
using Flux.Losses: mse, mae

const SCRIPT_DIR = @__DIR__
const PROJECT_ROOT = dirname(SCRIPT_DIR)
const DEFAULT_BASE_DIR = joinpath(PROJECT_ROOT, "data")
const DEFAULT_OUT_DIR = joinpath(SCRIPT_DIR, "results", "crnn_train30")

function get_arg(args, flag, default)
    idx = findfirst(==(flag), args)
    return idx !== nothing ? args[idx + 1] : default
end

function load_benchmark_trial(trial, noise_key, base_dir)
    filename = joinpath(
        base_dir,
        "M20",
        @sprintf("trial_%04d_julia.npz", trial)
    )

    data = npzread(filename)

    t_eval = Float32.(data["t_eval"])
    tspan = Float32[0.0f0, t_eval[end]]
    tsteps = t_eval

    X_true = Float32.(data["X_true"])
    X_noise = Float32.(data[noise_key])
    initial_conditions = Float32.(data["initial_conditions"])

    M, T = size(X_true)
    n_pts = length(t_eval)
    n_exp = T ÷ n_pts
    n_spec = M

    ode_data_list = zeros(Float32, n_exp, n_spec, n_pts)
    denoised_data_list = zeros(Float32, n_exp, n_spec, n_pts)

    for i in 1:n_exp
        idx = (i - 1) * n_pts .+ (1:n_pts)
        ode_data_list[i, :, :] = X_noise[:, idx]
        denoised_data_list[i, :, :] = X_true[:, idx]
    end

    return tsteps, ode_data_list, denoised_data_list,
           initial_conditions, tspan, n_exp, n_spec, n_pts
end

function p2vec(p, nr, ns, p_cutoff=0.0, b0=-10.0)
    w_b = p[1:nr] .+ b0
    w_out = reshape(p[nr + 1:end], ns, nr)

    if p_cutoff > 0
        index = findall(abs.(w_out) .< p_cutoff)
        w_out[index] .= 0
    end

    w_in = clamp.(-w_out, 0, 2.5)
    return w_in, w_b, w_out
end

function crnn!(du, u, params, t)
    p, nr, ns, lb, ub = params
    w_in, w_b, w_out = p2vec(p, nr, ns)
    w_in_x = w_in' * @. log(clamp(u, lb, ub))
    du .= w_out * @. exp(w_in_x + w_b)
end

function predict_neuralode(X_i, p, tspan, tsteps, alg, nr, ns, lb, ub, abstol, reltol, maxiters)
    u0 = X_i[:, 1]
    params = (p, nr, ns, lb, ub)
    prob = ODEProblem(crnn!, u0, tspan, params, saveat=tsteps, abstol=abstol, reltol=reltol)

    pred = clamp.(Array(solve(
        prob,
        alg,
        u0 = u0,
        p = params;
        maxiters = maxiters,
        verbose = DEVerbosity(SciMLLogging.None()),
    )), -ub, ub)

    return pred
end

function loss_neuralode(p, X_i, tspan, tsteps, alg, nr, ns, lb, ub, abstol, reltol, maxiters)
    pred = predict_neuralode(X_i, p, tspan, tsteps, alg, nr, ns, lb, ub, abstol, reltol, maxiters)
    loss = mae(pred, X_i)
    return loss
end

function update_ode(p, n_exp_train, ode_data_list, opt_state, tspan, tsteps, alg, nr, ns, lb, ub, abstol, reltol, maxiters)
    train_indices = shuffle(1:n_exp_train)
    X_train = ode_data_list[train_indices, :, :]

    for i_exp in 1:n_exp_train
        X_train_i = X_train[i_exp, :, :]

        grad = Zygote.gradient(p) do x
            Zygote.forwarddiff(x) do x
                loss_neuralode(x, X_train_i, tspan, tsteps, alg, nr, ns, lb, ub, abstol, reltol, maxiters)
            end
        end
        Flux.update!(opt_state, p, grad[1])
    end
end

function run_trial(trial, noise, base_dir, out_dir, n_exp_train)
    n_epoch = 15000
    lr = 0.001
    beta_1, beta_2 = 0.9, 0.999
    lambda = 1.0f-8

    ns = 6
    nr = 6
    lb = 1.0f-5
    ub = 1.0f1
    b0 = -10.0
    p_cutoff = 0.0
    maxiters = 10000
    abstol = 1e-5
    reltol = 1e-2
    alg = Tsit5()

    Random.seed!(1000 + trial)

    tsteps, ode_data_list, denoised_data_list, initial_conditions,
        tspan, n_exp, ns, n_pts = load_benchmark_trial(trial, noise, base_dir)

    species = ["A", "P", "cat", "catA", "catI", "catAI"]

    if n_exp_train >= n_exp
        error("train_exps must be smaller than total experiments")
    end

    test_idx = n_exp

    opt = ADAMW(lr, (beta_1, beta_2), lambda)
    p = randn(Float32, nr * (ns + 1)) .* 1.0f-1
    opt_state = Flux.setup(opt, p)

    list_loss_train = Float32[]

    train_start = time()

    for epoch in 1:n_epoch
        update_ode(p, n_exp_train, ode_data_list, opt_state,
                   tspan, tsteps, alg, nr, ns, lb, ub, abstol, reltol, maxiters)

        loss_train_sum = 0.0f0
        for i_exp in 1:n_exp_train
            X_i = ode_data_list[i_exp, :, :]
            loss_train_sum += loss_neuralode(p, X_i, tspan, tsteps, alg, nr, ns, lb, ub, abstol, reltol, maxiters)
        end
        loss_train = loss_train_sum / n_exp_train

        push!(list_loss_train, loss_train)
    end

    elapsed = time() - train_start

    test_X_true = denoised_data_list[test_idx, :, :]
    test_pred = predict_neuralode(test_X_true, p, tspan, tsteps, alg, nr, ns, lb, ub, abstol, reltol, maxiters)
    test_ic = initial_conditions[:, test_idx]

    test_mae = mae(test_pred, test_X_true)
    test_mse = mse(test_pred, test_X_true)

    out_parent = joinpath(out_dir, "M20", @sprintf("trial_%04d", trial))
    mkpath(out_parent)

    losses_name = joinpath(out_parent, @sprintf("crnn_noise_%s.npz", noise))
    npzwrite(losses_name, Dict(
        "train_losses" => Float32.(list_loss_train),
        "model" => p,
        "time" => elapsed,
        "test_pred" => Float32.(test_pred),
        "test_true" => Float32.(test_X_true),
        "test_ic" => Float32.(test_ic),
        "test_mae" => Float32(test_mae),
        "test_mse" => Float32(test_mse),
    ))

    @printf("Trial %04d, noise %s:\n", trial, noise)
    @printf("  final train loss = %.6f\n", list_loss_train[end])
    @printf("  test MAE         = %.6f\n", test_mae)
    @printf("  test MSE         = %.6f\n", test_mse)
    @printf("  elapsed          = %.2f s\n\n", elapsed)
end

function main()
    start_trial = parse(Int, get_arg(ARGS, "--start", "0"))
    trials = parse(Int, get_arg(ARGS, "--trials", "1"))
    noise = get_arg(ARGS, "--noise", "X_0g")
    base_dir = get_arg(ARGS, "--base_dir", DEFAULT_BASE_DIR)
    out_dir = get_arg(ARGS, "--out_dir", DEFAULT_OUT_DIR)
    train_exps = parse(Int, get_arg(ARGS, "--train_exps", "29"))

    for trial in start_trial:(start_trial + trials - 1)
        run_trial(trial, noise, base_dir, out_dir, train_exps)
    end
end

main()