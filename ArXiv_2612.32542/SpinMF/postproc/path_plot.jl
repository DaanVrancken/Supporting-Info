using DrWatson
@quickactivate

using HubbardTN, TensorKit, MPSKit
using JLD2, DataFrames, Plots, Colors, Printf, LaTeXStrings

# ─── Configuration ────────────────────────────────────────────────────────────
 
DATA_DIR   = datadir("sims_paths")
OUTPUT_DIR = plotsdir()
 
# ─── Load all files ───────────────────────────────────────────────────────────

# Data structure: (U, s) => path => init => [(j1, j2, F, ms)]
const GroupDict = Dict{Tuple{Float64,Float64},
    Dict{Int, Dict{String, Vector{Tuple{Float64,Float64,Float64,Float64}}}}}

# Helper to compute staggered magnetization along the z-axis
function compute_staggered_mag(spins::Matrix{Float64}, theta::Float64)
    # sz = spins[:, 3]
    # N = length(sz)
    # staggered_sum = sum((-1)^(i-1) * sz[i] for i in 1:N)
    # return staggered_sum / N
    return 4*spins[1,3]*spins[1,3]*cos(theta)
end

"""
load_all_files(data_dir::String) :: GroupDict
Load all simulation data from .jld2 files in data_dir.
Organizes results hierarchically by (U,s) groups, then by path, then by initialization.
Each entry contains a vector of (j1, j2, F, ms) tuples along the parameter path.
"""
function load_all_files(data_dir::String) :: GroupDict
    all_files = filter(f -> endswith(f, ".jld2"), readdir(data_dir; join=true))
    isempty(all_files) && error("No .jld2 files found in $data_dir")

    grouped  = GroupDict()
    n_loaded = 0
    n_failed = 0

    println("Parsing $(length(all_files)) files...")

    for fpath in all_files
        # DrWatson's parse_savename returns (prefix, params_dict, suffix)
        params = try
            parse_savename(basename(fpath))[2]
        catch e
            @warn "Could not parse filename: $(basename(fpath)): $e"
            n_failed += 1
            continue
        end

        # Extract parameters from filename
        local U, init, j1, j2, path, s
        try
            U    = Float64(params["U"])
            init = String(params["init"])
            j1   = Float64(params["j1"])
            j2   = Float64(params["j2"])
            path = Int(params["path"])
            s    = Float64(params["s"])
        catch e
            @warn "Missing/wrong params in $(basename(fpath)): $e"
            n_failed += 1
            continue
        end

        # Load free energy and spins from file
        local F_val, spins_mat, theta
        try
            jldopen(fpath, "r") do f
                F_val = f["F"]
                spins_mat = f["spins"]
                theta, _ = f["angles"]
            end
        catch e
            @warn "Failed to load $fpath: $e"
            n_failed += 1
            continue
        end

        # Compute staggered magnetization instantly
        ms_val = compute_staggered_mag(spins_mat, theta)

        # Organize into nested dictionaries
        us_key = (U, s)
        haskey(grouped, us_key)             || (grouped[us_key] = Dict())
        haskey(grouped[us_key], path)       || (grouped[us_key][path] = Dict())
        haskey(grouped[us_key][path], init) || (grouped[us_key][path][init] = Tuple{Float64,Float64,Float64,Float64}[])

        # FIX HERE: Appended ms_val inside the tuple to make it a 4-tuple
        push!(grouped[us_key][path][init], (j1, j2, F_val, ms_val))
        n_loaded += 1
    end

    if n_failed > 0
        println("Skipped $n_failed files due to parsing errors.")
    end
    println("Loaded $n_loaded files successfully.")
    isempty(grouped) && error("No data loaded — check DATA_DIR and file format")
    return grouped
end

# ─── Parametric coordinate computation ────────────────────────────────────────

"""
    compute_r(j1::Float64, j2::Float64,
              start::Tuple{Float64,Float64},
              stop::Tuple{Float64,Float64}) :: Float64

Compute normalized path parameter r ∈ [0,1] such that j = start*(1-r) + stop*r.
Uses whichever component (j1 or j2) varies most along the path.
Returns 0.0 for a degenerate path (both components constant).
"""
function compute_r(j1::Float64, j2::Float64,
                   start::Tuple{Float64,Float64},
                   stop::Tuple{Float64,Float64}) :: Float64
    delta_j1 = stop[1] - start[1]
    delta_j2 = stop[2] - start[2]
    if abs(delta_j1) > 1e-12
        return (j1 - start[1]) / delta_j1
    elseif abs(delta_j2) > 1e-12
        return (j2 - start[2]) / delta_j2
    else
        return 0.0
    end
end

# ─── Plotting ─────────────────────────────────────────────────────────────────

# ─── Plotting configuration ───────────────────────────────────────────────────

const INIT_COLORS  = [:dodgerblue, :crimson, :forestgreen, :darkorange,
                      :mediumpurple, :deeppink, :saddlebrown, :teal]
const INIT_MARKERS = [:circle, :diamond, :utriangle, :star5,
                      :square, :dtriangle, :pentagon, :hexagon]

"""
    make_plots(grouped::GroupDict, output_dir::String) :: Nothing

Generate path plots for each (U, s) group. For each group, creates three subplots
(one per path), showing free energy F as a function of the path parameter r.
Colors and markers are assigned consistently across all paths in a group.
"""
function make_plots(grouped::GroupDict, output_dir::String) :: Nothing
    n_plots = 0

    for (us_key, path_dict) in sort(collect(grouped), by=first)
        U, s = us_key

        all_inits = sort(collect(reduce(union, keys(id) for (_, id) in path_dict)))
        init_color  = Dict(init => INIT_COLORS[mod1(i, length(INIT_COLORS))] 
                          for (i, init) in enumerate(all_inits))
        init_marker = Dict(init => INIT_MARKERS[mod1(i, length(INIT_MARKERS))] 
                          for (i, init) in enumerate(all_inits))

        # Create subplots for each of the three paths
        subplots = map(1:3) do p
            if !haskey(path_dict, p)
                return plot(; title="path $p", legend=false,
                             xlabel="r", ylabel="F",
                             framestyle=:box, grid=false, minorticks=true,
                             background_color_inside=:grey95,
                             left_margin=1Plots.mm, right_margin=1Plots.mm) # Tight margins for empty panels
            end

            # Collect all points to find boundaries
            pts_in_path = [pt for (_, pts) in path_dict[p] for pt in pts]
            if isempty(pts_in_path)
                return plot(; title="path $p (empty)")
            end

            min_j1, max_j1 = extrema(pt[1] for pt in pts_in_path)
            min_j2, max_j2 = extrema(pt[2] for pt in pts_in_path)
            p_start = (min_j1, min_j2)
            p_stop  = (max_j1, max_j2)
            
            ylabel_str = (p == 1) ? L"4 \;\langle \mathbf{S}_{\mathrm{i},0} \cdot \mathbf{S}_{\mathrm{i},1} \rangle" : "F/t"

            # Initialize subplot (Grid turned off, minor ticks turned on, tighter horizontal padding)
            sp = plot(; title="path $p", xlabel="r", ylabel=ylabel_str,
                        legend=false, framestyle=:box,
                        grid=false, minorticks=true,
                        left_margin=2Plots.mm, right_margin=1Plots.mm, # Shrinks the gap between panels
                        size=(300, 300))

            # Plot data for each initialization
            for init in all_inits
                haskey(path_dict[p], init) || continue
                
                # Sort points along the path
                current_pts = sort(path_dict[p][init],
                                   by=pt -> compute_r(pt[1], pt[2], p_start, p_stop))
                
                rs = [compute_r(pt[1], pt[2], p_start, p_stop) for pt in current_pts]
                Fs = [pt[3] for pt in current_pts]
    
                # 2. On Path 1, also plot the Staggered Magnetization
                if p == 1
                    ms_vals = [pt[4] for pt in current_pts] 
                    
                    # Plot as a dashed line to visually differentiate it from Free Energy
                    plot!(sp, rs, ms_vals;
                          label="", color=init_color[init],
                          linestyle=:dash, linewidth=1.5,
                          marker=init_marker[init], markersize=5,
                          markeralpha=1.0)
                else
                    plot!(sp, rs, Fs;
                      label="", color=init_color[init],
                      marker=init_marker[init], markersize=5,
                      linewidth=1.5, markerstrokewidth=0.8)
                end
            end
            
            xlims!(sp, 0, 1)

            # ─── Customizations for Path 1 ────────────────────────────────────
            if p == 1
                # Draw a vertical line at r = 0.5
                vline!(sp, [0.5], color=:gray, linestyle=:dot, linewidth=1.2, label="")
                
                # Explicitly place labels at y = 0.0
                label_y = 0.0
                
                # Annotate θ = 0 on the left side (r = 0.25) and θ = π on the right side (r = 0.75)
                annotate!(sp, [(0.25, label_y, text(L"\theta=0", 12, :center, :darkgray)),
                               (0.75, label_y, text(L"\theta=\pi", 12, :center, :darkgray))])
            end
            # ──────────────────────────────────────────────────────────────────

            sp
        end

        # --- Build a narrow vertical legend-only panel ---
        legend_panel = plot(framestyle=:none, xlims=(0,1), ylims=(0,1),
                            legend=false, ticks=nothing, grid=false,
                            left_margin=0Plots.mm, right_margin=1Plots.mm,
                            top_margin=0Plots.mm, bottom_margin=0Plots.mm)

        if !isempty(all_inits)
            N = length(all_inits)
            ys = N > 1 ? collect(range(0.9, 0.1, length=N)) : [0.5]
            text_offset = N > 4 ? 0.045 : 0.055

            for (i, init) in enumerate(all_inits)
                yc = ys[i]
                scatter!(legend_panel, [0.5], [yc];
                         color=init_color[init], marker=init_marker[init],
                         markersize=6, markerstrokewidth=0.8, label="")
                annotate!(legend_panel, 0.5, yc - text_offset, text(init, :center, 9))
            end
        end

        # Assemble horizontal panels with reduced layout width allocating for the legend
        fig = plot(subplots..., legend_panel;
                   layout=grid(1, 4, widths=[1/3.05, 1/3.05, 1/3.05, 0.05/3.05]),
                   size=(950, 300), # Slightly narrowed canvas to bring things closer together
                   plot_titlefontsize=13,
                   left_margin=4Plots.mm,   # Breathing room for left-most y-axis label
                   right_margin=1Plots.mm,  # Minimal padding on the far right
                   bottom_margin=5Plots.mm,
                   top_margin=2Plots.mm)

        fout = joinpath(output_dir, savename((; U, s), "pdf"))
        savefig(fig, fout)
        println("Saved: $fout")
        n_plots += 1
    end
    println("\nDone — $n_plots plot(s) written to $output_dir/")
end

# ─── Main ─────────────────────────────────────────────────────────────────────

grouped = load_all_files(DATA_DIR)
make_plots(grouped, OUTPUT_DIR)
