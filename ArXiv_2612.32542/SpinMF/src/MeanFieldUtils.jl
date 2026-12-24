module MeanFieldUtils

using LinearAlgebra, ThreadPinning
using HubbardTN, MPSKit

export build_J_matrix, build_J_matrix2,
       initial_spins, initial_spins_set, initial_spins_set_expanded,
       initial_spins_nc, initial_spins_set_nc,
       linear_mix, diis_mix, DIISState,
       fix_spin_gauge, spin_converged,
       mft_free_energy,
       run_scf, run_scf_nc

function __init__()
    LinearAlgebra.BLAS.set_num_threads(1)
    if haskey(ENV, "SLURM_JOB_ID") || haskey(ENV, "JOB_ID") || haskey(ENV, "PBS_JOBID")
        ThreadPinning.pinthreads(:affinitymask)
    else
        ThreadPinning.pinthreads(:cores)
    end
    println("Running on $(Threads.nthreads()) threads.")
end


# ===========================================================================
# Shared utilities
# ===========================================================================

"""
    build_J_matrix(cell_width, j1, j2) -> Matrix{Float64}

Construct the (cell_width × cell_width) interchain coupling matrix for the
triangular geometry:
  - j1 on the diagonal       : same-index coupling (vertical bond J)
  - j2 on super/sub-diagonal : ±1 index coupling (diagonal bond J')
  - periodic wrap at corners
"""
function build_J_matrix(cell_width::Int, j1::Float64, j2::Float64)
    J = zeros(Float64, cell_width, cell_width)
    for i in 1:cell_width
        J[i, i] = j1
        j_plus  = mod1(i + 1, cell_width)
        J[i, j_plus] += j2
        J[j_plus, i] += j2
    end
    return J
end

"""
    build_J_matrix(cell_width, j) -> Matrix{Float64}

Construct the (cell_width × cell_width) interchain coupling matrix for the
triangular geometry:
  - j on the diagonal   : same-index coupling (vertical bond J)
  - j on super-diagonal : +1 index coupling (diagonal bond J)
  - periodic wrap at corners
"""
function build_J_matrix(cell_width::Int, j::Float64)
    J = zeros(Float64, cell_width, cell_width)
    for i in 1:cell_width
        J[i, i] = j
        j_plus  = mod1(i + 1, cell_width)
        J[i, j_plus] += j
    end
    return J
end

"""
    build_J_matrix2(cell_width, j1, j2) -> Matrix{Float64}

Construct the (cell_width × cell_width) interchain coupling matrix for the
extended triangular geometry:
  - j1 on the diagonal      : same-index coupling (vertical bond J)
  - j1 on super-diagonal    : +1 index coupling (diagonal bond J)
  - j2 on the NNN diagonals : -1 and +2 index coupling
  - periodic wrap at corners
"""
function build_J_matrix2(cell_width::Int, j1::Float64, j2::Float64)
    J = zeros(Float64, cell_width, cell_width)
    for i in 1:cell_width
        J[i, i] = j1
        j_plus  = mod1(i + 1, cell_width)
        j_plus2 = mod1(i + 2, cell_width)
        j_min2  = mod1(i - 1, cell_width)
        J[i, j_plus]  += j1
        J[i, j_plus2] += j2
        J[i, j_min2]  += j2
    end
    return J
end

"""
    linear_mix(s_old, s_new, α) -> same type as s_old

Simple linear mixing:  s_out = (1 - α)*s_old + α*s_new
α ∈ (0, 1]. Works for both Vector and Matrix inputs.
"""
function linear_mix(s_old::AbstractArray, s_new::AbstractArray, α::Float64)
    @assert 0.0 < α <= 1.0 "Mixing parameter α must be in (0, 1]"
    return (1.0 - α) .* s_old .+ α .* s_new
end

"""
    DIISState(m=6)

Mutable state for Pulay/DIIS mixing. Holds the last `m` (input, residual)
pairs as flattened vectors, so it works identically for collinear (N-vector)
and noncollinear (3N-vector) inputs.
"""
mutable struct DIISState
    m       :: Int
    history :: Vector{Tuple{Vector{Float64}, Vector{Float64}}}
end
DIISState(m::Int=6) = DIISState(m, Vector{Tuple{Vector{Float64}, Vector{Float64}}}())

"""
    diis_mix(state, s_old, s_new; α=0.3) -> same type as s_old

Pulay/DIIS mixing. Finds the optimal linear combination of the last `m`
input vectors that minimises the residual norm, then returns that combination
as the next input.

Inputs are flattened internally, so both Vector and Matrix are accepted.
Falls back to linear mixing with weight `α` when the history is too short
or the Gram matrix is singular.
"""
function diis_mix(state::DIISState,
                  s_old::AbstractArray,
                  s_new::AbstractArray;
                  α::Float64=0.3)

    shape   = size(s_old)
    r       = vec(s_new) .- vec(s_old)
    push!(state.history, (vec(s_old), r))
    length(state.history) > state.m && popfirst!(state.history)

    n = length(state.history)
    n < 2 && return reshape(linear_mix(vec(s_old), vec(s_new), α), shape)

    B = [dot(state.history[i][2], state.history[j][2]) for i in 1:n, j in 1:n]

    for i in 1:n, j in i+1:n
        cos_angle = dot(state.history[i][2], state.history[j][2])/(norm(state.history[i][2])*norm(state.history[j][2]))
        if cos_angle < -0.95
            @warn "DIIS: oscillation detected between iterations $i and $j, purging history."
            empty!(state.history)
            return linear_mix(s_old, s_new, α * 0.5)
        end
    end

    B_ext          = zeros(Float64, n+1, n+1)
    B_ext[1:n,1:n] = B
    B_ext[1:n,n+1] .= 1.0
    B_ext[n+1,1:n] .= 1.0
    rhs            = zeros(Float64, n+1)
    rhs[n+1]       = 1.0

    coeffs = try
        B_ext \ rhs
    catch e
        @warn "DIIS: singular system, falling back to linear mixing. ($e)"
        return reshape(linear_mix(vec(s_old), vec(s_new), α), shape)
    end

    c = coeffs[1:n]
    if any(abs.(c) .> 1e3)
        @warn "DIIS: large coefficients (max=$(maximum(abs.(c)))), falling back to linear mixing."
        return reshape(linear_mix(vec(s_old), vec(s_new), α), shape)
    end

    s_diis = sum(c[i] .* state.history[i][1] for i in 1:n)
    return reshape(s_diis, shape)
end


# ===========================================================================
# Collinear spin initialisation
# ===========================================================================

"""
    initial_spins(cell_width, config; m=0.5, q=π/2) -> Vector{Float64}

Generate collinear initial spin configurations.

  :afm    -> staggered  [+m, -m, +m, -m, ...]
  :fm     -> uniform    [+m, +m, +m, +m, ...]
  :spiral -> [m*cos(q*(i-1)) for i in 1:cell_width]
  :random -> uniform random in [-m, +m]
  :zero   -> all zeros
"""
function initial_spins(cell_width::Int, config::Symbol;
                       m::Real=0.5, q::Real=π/2)
    if config == :afm
        return [Float64(m) * (-1.0)^(i-1) for i in 1:cell_width]
    elseif config == :fm
        return fill(Float64(m), cell_width)
    elseif config == :spiral
        return [Float64(m) * cos(q * (i-1)) for i in 1:cell_width]
    elseif config == :random
        return Float64(m) * (2.0 * rand(cell_width) .- 1.0)
    elseif config == :zero
        return zeros(Float64, cell_width)
    else
        error("Unknown config :$config. Choose :afm, :fm, :spiral, :random, or :zero.")
    end
end

"""
    initial_spins_set(cell_width; m=0.5) -> Vector{Pair{Symbol, Vector{Float64}}}

Standard covering set of collinear initial conditions:
AFM, FM, spiral at q=π/2 and q=π/4, and one random draw.
"""
function initial_spins_set(cell_width::Int; m::Real=0.5)
    return [
        :afm      => initial_spins(cell_width, :afm;    m=m),
        :fm       => initial_spins(cell_width, :fm;     m=m),
        :spiral_2 => initial_spins(cell_width, :spiral; m=m, q=π/2),
        :spiral_4 => initial_spins(cell_width, :spiral; m=m, q=π/4),
        :random   => initial_spins(cell_width, :random; m=m),
    ]
end

"""
    initial_spins_set_expanded(cell_width; m=0.5, max_divisor=cell_width)

Exhaustive Ising-like seed set: generates all symmetry-distinct ±m patterns
for all periods p that divide cell_width (up to max_divisor).
Filters by translation and spin-flip symmetry.
"""
function initial_spins_set_expanded(cell_width::Int;
                                    m::Real=0.5,
                                    max_divisor::Int=cell_width)
    unique_vectors = Vector{Vector{Float64}}()
    periods = [d for d in 1:cell_width if cell_width % d == 0 && d <= max_divisor]

    for p in periods
        p > 12 && @warn "Period p=$p: scanning 2^$p patterns may be slow."
        for i in 0:(2^p - 1)
            bits   = [(i >> j) & 1 for j in 0:(p-1)]
            pat    = [b == 1 ? Float64(m) : -Float64(m) for b in bits]
            full_v = repeat(pat, outer=div(cell_width, p))

            is_new = true
            for existing in unique_vectors
                temp = copy(existing)
                for _ in 1:cell_width
                    if full_v ≈ temp || full_v ≈ -temp
                        is_new = false; break
                    end
                    temp = circshift(temp, 1)
                end
                !is_new && break
            end
            is_new && push!(unique_vectors, full_v)
        end
    end

    return [Symbol("seed_$(i)") => fix_spin_gauge(v) for (i, v) in enumerate(unique_vectors)]
end


# ===========================================================================
# Noncollinear spin initialisation
# ===========================================================================

"""
    initial_spins_nc(cell_width, config; m=0.5, q=π, axis=:z) -> Matrix{Float64}

Generate noncollinear initial spin configurations as an (N × 3) matrix,
where row i is [Sx, Sy, Sz] for site i.

  :afm       -> collinear staggered along `axis`
  :fm        -> collinear uniform along `axis`
  :spiralxz -> coplanar spiral in xz: [m*sin(qi), 0, m*cos(qi)]
  :spiralxy -> coplanar spiral in xy: [m*cos(qi), m*sin(qi), 0]
  :random    -> random unit vectors scaled by m
  :zero      -> all zeros
"""
function initial_spins_nc(cell_width::Int, config::Symbol;
                          m::Real=0.5, q::Real=π, axis::Symbol=:z)
    S  = zeros(Float64, cell_width, 3)
    ax = axis == :x ? 1 : axis == :y ? 2 : 3

    if config == :afm
        for i in 1:cell_width; S[i, ax] = Float64(m) * (-1.0)^(i-1); end
    elseif config == :fm
        for i in 1:cell_width; S[i, ax] = Float64(m); end
    elseif config == :spiralxz
        for i in 1:cell_width
            S[i, 1] = Float64(m) * sin(q * (i-1))
            S[i, 3] = Float64(m) * cos(q * (i-1))
        end
    elseif config == :spiralxy
        for i in 1:cell_width
            S[i, 1] = Float64(m) * cos(q * (i-1))
            S[i, 2] = Float64(m) * sin(q * (i-1))
        end
    elseif config == :random
        for i in 1:cell_width
            v = randn(3); S[i, :] = Float64(m) * v / norm(v)
        end
    elseif config == :zero
        # already zero
    else
        error("Unknown config :$config. " *
              "Choose :afm, :fm, :spiralxz, :spiralxy, :random, or :zero.")
    end
    return S
end

"""
    initial_spins_set_nc(cell_width; m=0.5) -> Vector{Pair{Symbol, Matrix{Float64}}}

Covering set of noncollinear initial conditions: collinear AFM/FM along x
and z, coplanar spirals in xz and xy at q=π/2 and q=π/4, and one random draw.
"""
function initial_spins_set_nc(cell_width::Int; m::Real=0.5)
    return [
        :afm       => initial_spins_nc(cell_width, :afm;      m=m, axis=:z),
        :fm        => initial_spins_nc(cell_width, :fm;       m=m, axis=:z),
        :spiralxz2 => initial_spins_nc(cell_width, :spiralxz; m=m, q=π/2),
        :spiralxz4 => initial_spins_nc(cell_width, :spiralxz; m=m, q=π/4),
        :zero      => initial_spins_nc(cell_width, :zero;     m=m),
        :random    => initial_spins_nc(cell_width, :random;   m=m),
    ]
end


# ===========================================================================
# Gauge fixing  (dispatched on Vector vs Matrix)
# ===========================================================================

"""
    fix_spin_gauge(spins::Vector{Float64}) -> Vector{Float64}

Collinear gauge: fix the sign so the first non-negligible element is positive.
Removes the Z₂ (global spin-flip) degeneracy of AFM solutions.
"""
function fix_spin_gauge(spins::Vector{Float64})
    tol = 1e-6 * maximum(abs, spins; init=1e-12)
    for s in spins
        abs(s) > tol && return s > 0 ? copy(spins) : -spins
    end
    return copy(spins)
end

# gauge fix also translation (allow for shift throughout chains)
# add tag similar to fm_inter for shift?
function fix_spin_gauge_new(spins::Vector{Float64})
    spins_ = copy(spins)
    m, idx = findmax(abs.(spins_))
    abs(spins_[1]) < m-0.05 && (spins_=circshift(spins_, 1-idx))

    tol = 1e-6 * m
    for s in spins_
        abs(s) > tol && return s > 0 ? spins_ : -spins_
    end

    return spins_
end

"""
    fix_spin_gauge(S::Matrix{Float64}) -> Matrix{Float64}

Noncollinear gauge: remove the global SO(3) rotation degeneracy by fixing
the first spin with norm larger than `norm_threshold` along the +z direction,
then applying the same rotation to all other spins.
"""
function fix_spin_gauge(S::Matrix{Float64})
    N = size(S, 1)
    S = copy(S)
    tol = 1e-6*maximum(norm.(eachrow(S)); init=1e-12)

    ref = findfirst(i -> norm(S[i, :]) > tol, 1:N)
    isnothing(ref) && return S

    m_ref   = S[ref, :]
    mag_ref = norm(m_ref)

    z_hat = [0.0, 0.0, 1.0]
    n_hat = m_ref / mag_ref

    if norm(n_hat - z_hat) < 1e-10
        R1 = Matrix(1.0I, 3, 3)
    elseif norm(n_hat + z_hat) < 1e-10
        R1 = Diagonal([-1.0, 1.0, -1.0])
    else
        ax = cross(n_hat, z_hat)
        s  = norm(ax); c = dot(n_hat, z_hat)
        K  = [0.0 -ax[3] ax[2]; ax[3] 0.0 -ax[1]; -ax[2] ax[1] 0.0]
        R1 = I(3) + K + K^2 * (1 - c) / s^2
    end
    for i in 1:N; S[i, :] = R1 * S[i, :]; end

    # Fix azimuthal angle by rotating around z
    sec = findfirst(i -> norm(S[i, 1:2]) > tol, 1:N)
    isnothing(sec) && return S

    φ  = atan(S[sec, 2], S[sec, 1])
    cφ = cos(-φ); sφ = sin(-φ)
    Rz = [cφ -sφ 0.0; sφ cφ 0.0; 0.0 0.0 1.0]
    for i in 1:N; S[i, :] = Rz * S[i, :]; end

    return S
end

"""
    spin_gauge_angles(S::Matrix{Float64}; norm_threshold::Float64 = 1e-6) -> (Float64, Float64)

Returns the two angles that describe the gauge-fixing rotation applied to S:

  1. θ — polar angle of the first spin (with norm > norm_threshold) before fixing,
           i.e. the angle it makes with +z.
  2. φ — azimuthal angle of the first spin with significant in-plane component
           after the polar rotation, i.e. the rotation around z that is undone
           in step 2.
"""
function spin_gauge_angles(S::Matrix{Float64})
    N = size(S, 1)
    tol = 1e-6 * maximum(norm.(eachrow(S)); init=1e-12)

    ref = findfirst(i -> norm(S[i, :]) > tol, 1:N)
    isnothing(ref) && return (NaN, NaN)

    m_ref = S[ref, :]
    θ = acos(clamp(m_ref[3] / norm(m_ref), -1.0, 1.0))

    # Apply step 1 rotation
    S_step1 = copy(S)
    z_hat = [0.0, 0.0, 1.0]
    n_hat = m_ref / norm(m_ref)
    if norm(n_hat - z_hat) < 1e-10
        R1 = Matrix(1.0I, 3, 3)
    elseif norm(n_hat + z_hat) < 1e-10
        R1 = Diagonal([-1.0, 1.0, -1.0])
    else
        ax = cross(n_hat, z_hat)
        s  = norm(ax); c = dot(n_hat, z_hat)
        K  = [0.0 -ax[3] ax[2]; ax[3] 0.0 -ax[1]; -ax[2] ax[1] 0.0]
        R1 = I(3) + K + K^2 * (1 - c) / s^2
    end
    for i in 1:N; S_step1[i, :] = R1 * S_step1[i, :]; end

    # φ is the azimuthal angle of the first spin with non-negligible in-plane component
    sec = findfirst(i -> norm(S_step1[i, 1:2]) > tol, 1:N)
    φ = isnothing(sec) ? 0.0 : atan(S_step1[sec, 2], S_step1[sec, 1])

    return (θ, φ)
end


# ===========================================================================
# Convergence check  (dispatched on Vector vs Matrix)
# ===========================================================================

"""
    spin_converged(s_prev, s_curr; tol=1e-4) -> Bool

Gauge-invariant convergence check for both collinear (Vector) and
noncollinear (Matrix) spin configurations. Applies fix_spin_gauge to
both inputs before comparing elementwise.
"""
function spin_converged(s_prev::AbstractArray, s_curr::AbstractArray;
                        tol::Float64=1e-4)
    return all(abs.(fix_spin_gauge(s_curr) .- fix_spin_gauge(s_prev)) .< tol)
end


# ===========================================================================
# MFT free energy  (dispatched on Vector vs Matrix)
# ===========================================================================

"""
    mft_free_energy(E0_total, spins, J, spins_star) -> Float64

Corrected MFT free energy per site:

    F/N = e0 - (1/2N) * Σᵢ hᵢ · ⟨Sᵢ⟩

where hᵢ = Σⱼ J[i,j] * spins_star[j] and e0 = E0_total / N.
The factor 1/2 removes the double-counting of each interchain bond.

Works for both:
  - collinear:    spins and spins_star are Vectors  (hᵢ and ⟨Sᵢ⟩ are scalars)
  - noncollinear: spins and spins_star are (N×3) Matrices  (hᵢ · ⟨Sᵢ⟩ is a dot product)

Convenience method with spins_star = spins (translationally invariant ansatz):
    mft_free_energy(E0_total, spins, J)
"""
function mft_free_energy(E0_total::Real,
                         spins::Vector{Float64},
                         J::Matrix{Float64},
                         spins_star::Vector{Float64})
    N          = length(spins)
    e0         = real(E0_total) / N
    h          = J * spins_star
    correction = 0.5 * dot(h, spins) / N
    return e0 - correction
end

function mft_free_energy(E0_total::Real,
                         S::Matrix{Float64},
                         J::Matrix{Float64},
                         S_star::Matrix{Float64})
    N          = size(S, 1)
    e0         = real(E0_total) / N
    H_field    = J * S_star           # (N × 3) effective field matrix
    correction = 0.5 * sum(H_field .* S) / N
    return e0 - correction
end

function mft_free_energy(E0_total::Real, spins::AbstractArray, J::Matrix{Float64})
    return mft_free_energy(E0_total, spins, J, spins)
end


# ===========================================================================
# Collinear SCF loop
# ===========================================================================

"""
    run_scf(calc0; max_iter=50, α=0.3, tol=1e-4, svalue=2.5) -> Dict

Collinear self-consistent mean-field loop using iDMRG + DIIS mixing.
Spins are measured via `density_spin` and tracked as a Vector{Float64}.

# Returns Dict with: "spins", "E0", "F", "inter_FM", "converged", "psi", "calc"
"""
function run_scf(calc0::CalcConfig; max_iter=50, α=0.3, tol=1e-4, svalue=2.5, psi_init=nothing)
    symm  = calc0.symmetries
    cw    = symm.cell_width
    model = calc0.hubbard
    J     = calc0.terms[1].J
    spins = copy(calc0.terms[1].spins)
    spins_prev = copy(spins)

    calc       = calc0
    ψ₀         = psi_init
    diis_state = DIISState(6)
    converged  = false
    inter_FM   = false
    E0_total   = NaN
    F          = NaN

    for iter in 1:max_iter
        println("--- Iteration: $iter ---")

        gs = compute_groundstate(calc; svalue=svalue, init_state=ψ₀)
        ψ  = gs["groundstate"];  ψ₀ = ψ
        H  = gs["ham"]

        E0_raw   = expectation_value(ψ, H)
        E0_total = sum(real(E0_raw))
        println("Groundstate energy per site: ", E0_total / cw)

        up, down   = density_spin(ψ, calc)
        spins_raw  = vec((up - down) ./ 2)
        spins_new  = fix_spin_gauge(spins_raw)
        println("Spins: ", spins_new)

        F = mft_free_energy(E0_total, spins_raw, J, spins)
        println("MFT free energy per site: ", F, "\n")

        if spin_converged(spins_prev, spins_new; tol=tol) &&
           spin_converged(spins, spins_new; tol=tol)
            println("Converged at iteration $iter.")
            inter_FM = isapprox(spins_raw, spins_new)
            println(inter_FM ? "FM inter-chain order." : "AFM inter-chain order.")
            spins     = spins_new
            converged = true
            break
        elseif iter == max_iter
            @warn "Reached max iterations without convergence."
        end

        spins_mixed = diis_mix(diis_state, spins, spins_new; α=Float64(α))
        spins       = fix_spin_gauge(spins_mixed)
        spins_prev  = spins_new

        smf  = SpinMeanField(J, spins)
        calc = CalcConfig(symm, model, smf)
    end

    return Dict("spins" => spins, "E0" => E0_total, "F" => F,
                "inter_FM" => inter_FM, "converged" => converged,
                "psi" => ψ₀, "calc" => calc)
end


# ===========================================================================
# Noncollinear SCF loop
# ===========================================================================

"""
    run_scf_nc(calc0; max_iter=50, α=0.3, tol=1e-4, svalue=2.5) -> Dict

Noncollinear self-consistent mean-field loop. Tracks a full (N × 3) spin
matrix [Sx, Sy, Sz] per site, measured via expectation values of single-site
operators.

DIIS mixing operates on the flattened 3N vector and is reshaped back to
(N × 3) after each step. Gauge fixing uses the SO(3) convention.

# Returns Dict with: "spins" (N×3), "E0", "F", "converged", "psi", "calc"
"""
function run_scf_nc(calc0::CalcConfig; max_iter=50, α=0.3, tol=1e-4, svalue=2.5, psi_init=nothing)
    symm   = calc0.symmetries
    cw     = symm.cell_width
    model  = calc0.hubbard
    J      = calc0.terms[1].J
    S      = copy(calc0.terms[1].spins)   # (N × 3)
    S_prev = copy(S)

    calc       = calc0
    ψ₀         = psi_init
    diis_state = DIISState(6)
    converged  = false
    angles     = (NaN, NaN)
    E0_total   = NaN
    F          = NaN

    ps = calc.symmetries.particle_symmetry
    ss = calc.symmetries.spin_symmetry
    filling = calc.symmetries.filling
    sx = Sx(ps, ss; filling=filling)
    sy = Sy(ps, ss; filling=filling)
    sz = Sz(ps, ss; filling=filling)

    for iter in 1:max_iter
        println("--- Iteration: $iter ---")

        gs = compute_groundstate(calc; svalue=svalue, init_state=ψ₀)
        ψ  = gs["groundstate"];  ψ₀ = ψ
        H  = gs["ham"]

        E0_raw   = expectation_value(ψ, H)
        E0_total = sum(real(E0_raw))
        println("Groundstate energy per site: ", E0_total / cw)

        S_raw = zeros(Float64, cw, 3)
        for i in 1:cw
            S_raw[i, 1] = real(expectation_value(ψ, (i,)=>sx))
            S_raw[i, 2] = real(expectation_value(ψ, (i,)=>sy))
            S_raw[i, 3] = real(expectation_value(ψ, (i,)=>sz))
        end
        S_new = fix_spin_gauge(S_raw)
        println("Sx: ", [round(S_new[i, 1], digits=4) for i in 1:cw])
        println("Sy: ", [round(S_new[i, 2], digits=4) for i in 1:cw])
        println("Sz: ", [round(S_new[i, 3], digits=4) for i in 1:cw])

        F = mft_free_energy(E0_total, S_raw, J, S)
        println("MFT free energy per site: ", F, "\n")

        if spin_converged(S_prev, S_new; tol=tol) && spin_converged(S, S_new; tol=tol)
            println("Converged at iteration $iter.")
            angles    = spin_gauge_angles(S_raw)
            println("Gauge-fixing angles: θ = $(round(angles[1], digits=4)), φ = $(round(angles[2], digits=4))")
            S         = S_new
            converged = true
            break
        elseif iter == max_iter
            @warn "Reached max iterations without convergence."
        end

        S_mixed = diis_mix(diis_state, S, S_new; α=Float64(α))
        S       = fix_spin_gauge(S_mixed)
        S_prev  = S_new

        smf  = SpinMeanField(J, S)
        calc = CalcConfig(symm, model, smf)
    end

    return Dict("spins" => S, "E0" => E0_total, "F" => F, "angles" => angles,
                "converged" => converged, "psi" => ψ₀, "calc" => calc)
end


end