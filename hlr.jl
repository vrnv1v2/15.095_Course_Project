# =============================================================================
# hlr.jl — holistic logistic regression (Bertsimas & King, 2017), JuMP + Gurobi
#
# Chooses at most k terms from all candidate descriptors by solving a mixed-integer
# program with the logistic loss approximated by tangent lines:
#
#   min  Σᵢ tᵢ + (λ/2)‖β‖²
#   s.t. tᵢ ≥ ℓ(q) + ℓ'(q)(vᵢ − q)   for tangent points q,  tᵢ ≥ 0,  tᵢ ≥ −vᵢ
#        vᵢ = sᵢ(β₀ + zᵢᵀβ)          sᵢ = +1 for NRB, −1 for RB
#        zⱼ = 0 ⇒ βⱼ = 0,  |βⱼ| ≤ 10 zⱼ,  Σⱼ zⱼ ≤ k   (ridge term in perspective form βⱼ²/zⱼ)
#        at most one version (x, log(1+x), √x, x²) of each descriptor
#        z_a + z_b ≤ 1 for columns of different descriptors with |corr| > ρ̄
#        optional sign constraints per descriptor
#
# The program only chooses the terms. The coefficients used for prediction come from an
# exact ridge-logistic refit (Newton) on the chosen terms with the same λ; (λ/2)‖β‖² on the
# summed loss is the same scale as the Logistic model in notebook 02.
#
# Requires: common.jl loaded first (standardization helpers, SEED, to_labels), IAI (warm
# start), JuMP and Gurobi.
# =============================================================================
using JuMP, Gurobi

const HLR_TRANSFORMS = (:id, :log1p, :sqrt, :sq)
const HLR_TANGENTS   = range(-6.0, 6.0, length = 25)     # max loss approximation error ≈ 0.008
const HLR_BETA_BOUND = 10.0                               # on standardized columns; keeps the solver numerically safe
const HLR_DIAG       = NamedTuple[]                       # one row per solve, read by notebook 06
const HLR_THREADS    = Ref(0)                             # Gurobi threads per solve (0 = all cores)

const _HLR_ENV = Ref{Any}(nothing)
hlr_env() = (_HLR_ENV[] === nothing && (_HLR_ENV[] = Gurobi.Env()); _HLR_ENV[])

logloss(u)   = log1p(exp(-u))
logloss_d(u) = -1 / (1 + exp(u))
term_label(d, t) = t == :id ? d : t == :log1p ? "log(1+$d)" : t == :sqrt ? "√$d" : "$(d)²"

# ---- Candidate columns -------------------------------------------------------------
function transform_col(x, t)
    t == :id    && return x
    t == :log1p && return log1p.(max.(x, 0.0))     # clipped at 0: only offered for descriptors ≥ 0 in training
    t == :sqrt  && return sqrt.(max.(x, 0.0))
    t == :sq    && return x .^ 2
end

# Decide the candidate columns and their scaling on the training rows only.
function hlr_spec(X, fs; transforms = true)
    terms, cols = Tuple{String,Symbol}[], Vector{Float64}[]
    for d in fs
        x = Float64.(X[!, d])
        ts = !transforms ? (:id,) : minimum(x) >= 0 ? HLR_TRANSFORMS : (:id, :sq)
        kept = Vector{Float64}[]
        for t in ts
            c = transform_col(x, t)
            std(c) < 1e-12 && continue
            any(abs(cor(c, k)) > 0.9999 for k in kept) && continue      # e.g. a 0/1 count: x = x² = √x
            push!(kept, c); push!(terms, (d, t)); push!(cols, c)
        end
    end
    M = reduce(hcat, cols)
    (terms = terms, mu = vec(mean(M, dims = 1)), sd = vec(std(M, dims = 1)))
end
hlr_matrix(X, spec) = (reduce(hcat, [transform_col(Float64.(X[!, d]), t) for (d, t) in spec.terms]) .- spec.mu') ./ spec.sd'

function collinear_pairs(Z, terms, rho)
    R, P = cor(Z), size(Z, 2)
    [(a, b) for a in 1:P for b in a+1:P if terms[a][1] != terms[b][1] && abs(R[a, b]) > rho]
end

# ---- Warm start: IAI sparse logistic on the untransformed columns, made feasible ------
function hlr_warm_start(Z, y, terms, k, pairs)
    id = [j for j in eachindex(terms) if terms[j][2] == :id]
    lnr = IAI.OptimalFeatureSelectionClassifier(sparsity = k, random_seed = SEED)
    IAI.fit!(lnr, DataFrame(Z[:, id], ["c$j" for j in id]), to_labels(y))
    w = Dict(String(f) => abs(v) for (f, v) in IAI.get_prediction_weights(lnr)[1])
    chosen = Int[]
    for j in sort([j for j in id if get(w, "c$j", 0.0) != 0], by = j -> -w["c$j"])
        any((min(j, c), max(j, c)) in pairs for c in chosen) || push!(chosen, j)
    end
    chosen
end

# ---- Ridge logistic (same estimator as notebook 02) and Wald p-values ----------------
function hlr_ridge_logit(Z, y, λ; iters = 100)
    A = hcat(ones(size(Z, 1)), Z)
    P = Diagonal(vcat(0.0, fill(λ, size(Z, 2))))
    b = zeros(size(A, 2))
    for _ in 1:iters
        p = 1 ./ (1 .+ exp.(-A * b))
        step = (A' * (A .* (p .* (1 .- p))) + P) \ (A' * (y .- p) - P * b)
        b .+= step
        norm(step) < 1e-8 && break
    end
    p = 1 ./ (1 .+ exp.(-A * b))
    se = sqrt.(max.(diag(inv(A' * (A .* (p .* (1 .- p))) + P)), 0.0))
    b, se
end
function erfc_approx(x)                          # Numerical Recipes erfcc, relative error < 1.2e-7
    z = abs(x); t = 1 / (1 + 0.5z)
    r = t * exp(-z^2 - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
        t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))))
    x >= 0 ? r : 2 - r
end
wald_p(b, se) = se > 0 ? erfc_approx(abs(b / se) / sqrt(2)) : NaN

# ---- The mixed-integer program -------------------------------------------------------
function solve_hlr(Z, y, terms, k, λ, pairs; signs = Dict{String,Int}(), warm = Int[], time_limit = 60)
    n, P = size(Z)
    s = 2.0 .* y .- 1.0
    m = Model(() -> Gurobi.Optimizer(hlr_env()))
    set_silent(m); set_time_limit_sec(m, time_limit)
    HLR_THREADS[] > 0 && set_attribute(m, "Threads", HLR_THREADS[])
    @variable(m, b0)
    @variable(m, -HLR_BETA_BOUND <= β[1:P] <= HLR_BETA_BOUND)
    @variable(m, z[1:P], Bin)
    @variable(m, t[1:n] >= 0)
    @variable(m, v[1:n])
    @constraint(m, v .== s .* (b0 .+ Z * β))
    for q in HLR_TANGENTS
        @constraint(m, t .>= logloss(q) .+ logloss_d(q) .* (v .- q))
    end
    @constraint(m, t .>= -v)
    @constraint(m, [j = 1:P], !z[j] => {β[j] == 0})
    @constraint(m, [j = 1:P], β[j] <= HLR_BETA_BOUND * z[j])          # big-M on top of the indicator: tightens the relaxation
    @constraint(m, [j = 1:P], β[j] >= -HLR_BETA_BOUND * z[j])
    @constraint(m, sum(z) <= k)
    for d in unique(first.(terms))
        g = [j for j in 1:P if terms[j][1] == d]
        length(g) > 1 && @constraint(m, sum(z[g]) <= 1)
        if haskey(signs, d)
            for j in g
                terms[j][2] == :sq && continue                       # x² is not monotone for signed descriptors
                @constraint(m, signs[d] * β[j] >= 0)
            end
        end
    end
    for (a, c) in pairs
        @constraint(m, z[a] + z[c] <= 1)
    end
    # perspective form of the ridge term: r_j ≥ β_j² / (2 z_j), much tighter than β_j² with indicators
    @variable(m, r[1:P] >= 0)
    @constraint(m, [j = 1:P], [r[j], z[j], β[j]] in RotatedSecondOrderCone())
    @objective(m, Min, sum(t) + λ * sum(r))
    for j in 1:P
        set_start_value(z[j], j in warm ? 1.0 : 0.0)
    end
    secs = @elapsed optimize!(m)
    has_values(m) || error("HLR solve (k=$k, λ=$λ) found no solution: $(termination_status(m))")
    (support = findall(value.(z) .> 0.5), status = string(termination_status(m)),
     gap = relative_gap(m), seconds = secs)
end

# ---- fitfun / predfun for cv_generic (common.jl) -------------------------------------
# prm = (k, lambda, rho, transforms). `fs` is the candidate descriptor list (all 41).
function fit_hlr(X, y, fs, prm; signs = Dict{String,Int}(), time_limit = 60)
    spec  = hlr_spec(X, fs; transforms = prm.transforms)
    Z     = hlr_matrix(X, spec)
    pairs = collinear_pairs(Z, spec.terms, prm.rho)
    warm  = hlr_warm_start(Z, y, spec.terms, prm.k, Set(pairs))
    sol   = solve_hlr(Z, y, spec.terms, prm.k, prm.lambda, Set(pairs); signs = signs, warm = warm, time_limit = time_limit)
    S     = sol.support
    b, se = hlr_ridge_logit(Z[:, S], Float64.(y), prm.lambda)
    push!(HLR_DIAG, (k = prm.k, lambda = prm.lambda, rho = prm.rho, transforms = prm.transforms, n_train = length(y),
                     candidates = length(spec.terms), collinear_pairs = length(pairs), status = sol.status,
                     mip_gap = sol.gap, seconds = sol.seconds,
                     terms = join([term_label(spec.terms[j]...) for j in S], "; "),
                     descriptors = join(unique([spec.terms[j][1] for j in S]), "; ")))
    (spec = spec, support = S, b = b, se = se)
end
predict_hlr(m, X) = (A = hcat(ones(nrow(X)), hlr_matrix(X, m.spec)[:, m.support]); 1 ./ (1 .+ exp.(-A * m.b)))

hlr_descriptors(m) = unique([m.spec.terms[j][1] for j in m.support])
function hlr_terms_table(m)
    S = m.support
    DataFrame(term = vcat("intercept", [term_label(m.spec.terms[j]...) for j in S]),
              descriptor = vcat("", [m.spec.terms[j][1] for j in S]),
              transform = vcat("", [String(m.spec.terms[j][2]) for j in S]),
              coef_std = m.b, se = m.se, p_value = [wald_p(m.b[i], m.se[i]) for i in eachindex(m.b)],
              col_mean = vcat(NaN, m.spec.mu[S]), col_sd = vcat(NaN, m.spec.sd[S]))
end
