using DrWatson
@quickactivate

using HubbardTN, TensorKit, MPSKit

using JLD2, Plots, Colors, Printf, LaTeXStrings

# Publication figure settings
# Plots.jl uses pixels for `size`; at 100 dpi, convert the requested PDF
# width from points to pixels (1 inch = 72 pt).
const FIGURE_WIDTH_PT = 426.79135
const FIGURE_DPI = 100
const FIGURE_WIDTH_PX = FIGURE_WIDTH_PT * FIGURE_DPI / 72

# Prefer Arial. If it is unavailable, use a widely available sans-serif font.
const FONT_FAMILY = let
    fc_match = Sys.which("fc-match")
    if fc_match === nothing
        "sans-serif"
    else
        matched_font = read(`$fc_match -f "%{family}" Arial`, String)
        occursin(r"Arial"i, matched_font) ? "Arial" :
            (occursin(r"Liberation Sans"i, matched_font) ? "Liberation Sans" : "DejaVu Sans")
    end
end

default(fontfamily=FONT_FAMILY, dpi=FIGURE_DPI, guidefontsize=7, tickfontsize=6, legendfontsize=6, titlefontsize=8)

# Minimal change to the original palette: retain blue and olive, replace red
# with a muted purple to avoid the red/green color-vision conflict.
const PHASE_A_COLOR   = RGB(0.0, 0.0, 1.0)
const PHASE_C_COLOR   = RGB(0.5, 0.5, 0.0)
const PHASE_G_COLOR   = RGB(0.85, 0.15, 0.45)  # muted purple
const PHASE_SP4_COLOR = RGB(0.4, 0.0, 0.4)
const PHASE_SP8_COLOR = RGB(1.0, 0.55, 0.0)

# Load the phase diagram and path plot generation functions
include("phase_diagram.jl")
include("path_plot.jl")

# Main execution
println("Generating phase diagram plot...")
# Run phase diagram generation and extract the combined plot
phase_plot = let
    # Dictionary to store the lowest Free Energy (F) and phase for each (U, j1, j2)
    data = Dict{Float64, Dict{Tuple{Float64, Float64}, Tuple{Float64, Symbol}}}()
    directory = datadir("sims_intervals")
    
    # Find all .jld2 files in the target directory
    files = filter(f -> endswith(f, ".jld2"), readdir(directory, join=true))
    
    n_failed = 0
    println("Parsing $(length(files)) phase diagram files...")
    
    for fpath in files
        params = try
            parse_savename(basename(fpath))[2]
        catch e
            n_failed += 1
            continue
        end

        local U, init, j1, j2, s
        try
            U    = Float64(params["U"])
            init = String(params["init"])
            j1   = Float64(params["j1"])
            j2   = Float64(params["j2"])
            s    = Float64(params["s"])
        catch e
            n_failed += 1
            continue
        end
        
        # Load the free energy and spins
        jld_data = JLD2.load(fpath)
        F = jld_data["F"]
        spins = jld_data["spins"]
        
        phase = determine_phase(spins)
        
        # Initialize nested dictionaries if they don't exist
        if !haskey(data, U)
            data[U] = Dict{Tuple{Float64, Float64}, Tuple{Float64, Symbol}}()
        end
        
        # Compare with existing data to find the global minimum Free Energy
        if haskey(data[U], (j1, j2))
            current_min_F = data[U][(j1, j2)][1]
            if F < current_min_F
                data[U][(j1, j2)] = (F, phase)
            end
        else
            data[U][(j1, j2)] = (F, phase)
        end
    end
    
    # Build the phase diagrams
    individual_plots = Dict{Float64, Any}()
    
    start_end_points = Dict(
        (20.0, 1) => ([0.25, 0.25], [0.35, 0.05]), 
        (20.0, 2) => ([0.34, 0.7], [0.5, 0.7]),
        (20.0, 3) => ([0.85, 0.18], [0.85, 0.30])
    )

    for (U, lattice) in data
        println("Generating phase diagram for U = $U")
        
        j1_vals = sort(unique([k[1] for k in keys(lattice)]))
        j2_vals = sort(unique([k[2] for k in keys(lattice)]))
        
        boundary_points = [] 

        Δ_scan = 0.01
        Δ_j1 = 0.1
        Δ_j2 = 0.05

        # Scan vertically (fixed j1, changing j2)
        for j1 in j1_vals
            if round(j1/Δ_scan)%round(Δ_j1/Δ_scan) != 0.0
                continue
            end
            local_j2s = sort([k[2] for k in keys(lattice) if k[1] == j1])
            length(local_j2s)<=1 && continue
            
            found_transition = false
            for i in 1:(length(local_j2s)-1)
                p1, p2 = lattice[(j1, local_j2s[i])][2], lattice[(j1, local_j2s[i+1])][2]
                if p1 != p2
                    mid_j2 = (local_j2s[i] + local_j2s[i+1]) / 2.0
                    err_j2 = (local_j2s[i+1] - local_j2s[i])
                    push!(boundary_points, (j1, mid_j2, 0.0, err_j2))
                    found_transition = true
                end
            end

            if !found_transition
                if lattice[(j1, local_j2s[1])][2] == :FM
                    mid_j2 = local_j2s[1] - Δ_scan/2.0
                else
                    mid_j2 = local_j2s[end] + Δ_scan/2.0
                end
                err_j2 = Δ_scan
                push!(boundary_points, (j1, mid_j2, 0.0, err_j2))
            end
        end
        
        # Scan horizontally (fixed j2, changing j1)
        for j2 in j2_vals
            if round(j2/Δ_scan)%round(Δ_j2/Δ_scan) != 0.0
                continue
            end
            local_j1s = sort([k[1] for k in keys(lattice) if k[2] == j2])
            length(local_j1s)<=1 && continue

            found_transition = false
            for i in 1:(length(local_j1s)-1)
                p1, p2 = lattice[(local_j1s[i], j2)][2], lattice[(local_j1s[i+1], j2)][2]
                if p1 != p2
                    mid_j1 = (local_j1s[i] + local_j1s[i+1]) / 2.0
                    err_j1 = (local_j1s[i+1] - local_j1s[i])
                    push!(boundary_points, (mid_j1, j2, err_j1, 0.0))
                    found_transition = true
                end
            end

            if !found_transition
                if lattice[(local_j1s[1], j2)][2] == :FM
                    mid_j1 = local_j1s[1] - Δ_scan/2.0
                else
                    mid_j1 = local_j1s[end] + Δ_scan/2.0
                end
                err_j1 = Δ_scan
                push!(boundary_points, (mid_j1, j2, err_j1, 0.0))
            end
        end
        
        if isempty(boundary_points)
            println("No phase boundaries found for U = $U. Skipping plot.")
            continue
        end
        
        # Sort points to draw a connected line
        sort!(boundary_points, by = x -> (x[1], -x[2]))
        
        b_j1 = [p[1] for p in boundary_points]
        b_j2 = [p[2] for p in boundary_points]
        err_j1 = [p[3] for p in boundary_points]
        err_j2 = [p[4] for p in boundary_points]
        
        # Plotting
        min_j1, max_j1 = minimum(j1_vals), maximum(j1_vals)
        min_j2, max_j2 = minimum(j2_vals), maximum(j2_vals)
        
        plot_max_j1 = max(max_j1, maximum(b_j1))
        plot_max_j2 = max(max_j2, maximum(b_j2))

        p = plot(xlabel=L"J_\perp/t", ylabel=L"J'_\perp/t", 
                 xlims=(0.0, 1.0), ylims=(0.0, 1.0),
                 legend=:topright, framestyle=:box,
                 size = (187.2, 187.2),
                 left_margin   = -1Plots.mm,
                 right_margin  = 1Plots.mm,)
        
        annotate!(((0.97, 0.07), text(latexstring("U = $(Int(U))t"), :right, 9)))
        
        # Find intersection of curve and j2 = 0.5 * j1
        j1_cross = plot_max_j1
        for i in 1:(length(b_j1)-1)
            d1 = b_j2[i] - 0.5 * b_j1[i]
            d2 = b_j2[i+1] - 0.5 * b_j1[i+1]
            
            if d1 * d2 <= 0
                if d1 != d2
                    t = d1 / (d1 - d2)
                    j1_cross = b_j1[i] + t * (b_j1[i+1] - b_j1[i])
                else
                    j1_cross = b_j1[i]
                end
                break
            end
        end

        diag_j1 = Float64[]
        for x in 0.0:0.1:1.0
            if x < j1_cross - 1e-5
                push!(diag_j1, x)
            end
        end
        push!(diag_j1, j1_cross)
        diag_j2 = 0.5 .* diag_j1

        # Color regions
        cross_idx = findfirst(x -> x >= j1_cross - 1e-5, b_j1)
        if cross_idx === nothing; cross_idx = 1; end
        
        blue_poly_j1 = vcat(b_j1, reverse(b_j1), [b_j1[1]])
        blue_poly_j2 = vcat(b_j2, fill(plot_max_j2, length(b_j2)), [b_j2[1]])
        plot!(p, Shape(blue_poly_j1, blue_poly_j2), fillalpha=0.3, color=PHASE_A_COLOR, linecolor=:transparent, label="")

        cross_idx = findfirst(x -> x >= j1_cross - 1e-5, b_j1)
        if cross_idx === nothing; cross_idx = 1; end

        red_j1 = vcat(diag_j1, b_j1[cross_idx:end], [1.0])
        red_j2 = vcat(diag_j2, b_j2[cross_idx:end], [0.0])
        plot!(p, Shape(red_j1, red_j2), fillalpha=0.3, color=PHASE_G_COLOR, linecolor=:transparent, label="")

        olive_j1 = vcat(diag_j1, reverse(b_j1[1:cross_idx]), [0.0])
        olive_j2 = vcat(diag_j2, reverse(b_j2[1:cross_idx]), [1.0])
        plot!(p, Shape(olive_j1, olive_j2), fillalpha=0.3, color=PHASE_C_COLOR, linecolor=:transparent, label="")

        # Draw boundaries
        plot!(p, b_j1, b_j2, color=:black, linewidth=1.25, label="")
        scatter!(p, b_j1, b_j2, xerror=err_j1, yerror=err_j2, 
                 color=:black, markersize=2.5, label="")

        plot!(p, diag_j1, diag_j2, color=:black, linewidth=1.25, label="")
        scatter!(p, diag_j1[1:end-1], diag_j2[1:end-1], color=:black, markersize=2.5, label="")

        # Plot paths
        if any(k -> k[1] == U, keys(start_end_points))
            for k in keys(start_end_points)
                if k[1] == U
                    start, stop = start_end_points[k]
                    x = [start[1], stop[1]]
                    y = [start[2], stop[2]]
                    plot!(p, x, y, ls=:dot, label="", color=:white, linewidth=1.87)
                    annotate!(p, stop[1]+0.02, stop[2]+0.005, text("$(k[2])", :left, 8, :white))
                end
            end
        end

        individual_plots[U] = p
    end

    # Assemble the three panels into a single horizontal figure
    if length(individual_plots) >= 1
        sorted_Us = sort(collect(keys(individual_plots)))
        panels = [individual_plots[U] for U in sorted_Us]

        for (i, U) in enumerate(sorted_Us)
            p_panel = individual_plots[U]
            if i > 1
                plot!(p_panel, ylabel="", yformatter=_->"")
            end
        end

        legend_panel = plot(framestyle=:none, xlims=(0,1), ylims=(0,1),
                            legend=false, ticks=nothing, grid=false,
                            left_margin=0Plots.mm, right_margin=2Plots.mm,
                            top_margin=0Plots.mm, bottom_margin=0Plots.mm)

        entries = [(PHASE_A_COLOR, "A"), (PHASE_C_COLOR, "C"), (PHASE_G_COLOR, "G")]
        ys     = [0.78, 0.50, 0.22].-0.05
        box_w  = 0.40
        box_h  = 0.10
        x_left = 0.10

        for ((col, letter), yc) in zip(entries, ys)
            plot!(legend_panel,
                  Shape([x_left, x_left+box_w, x_left+box_w, x_left],
                        [yc, yc, yc+box_h, yc+box_h]),
                  fillalpha=0.3, color=col, linecolor=:transparent,
                  left_margin   = 0Plots.mm,
                  right_margin  = 0Plots.mm,)
            annotate!(legend_panel, x_left + box_w/2, yc - 0.06,
                      text(letter, :center, 7))
        end

        combined = plot(panels..., legend_panel,
                        layout = grid(1, length(panels) + 1,
                                      widths = vcat(fill(1/( length(panels) + 0.1),
                                                         length(panels)),
                                                    [0.1 / (length(panels) + 0.1)])),
                        size          = (300 * length(panels), 300),
                        left_margin   = [5Plots.mm -1Plots.mm -1Plots.mm -1Plots.mm],
                        right_margin  = 1Plots.mm,
                        bottom_margin = 5Plots.mm)
        
        combined
    end
end

println("Generating path plot...")
# Run path plot generation and extract one of the plots
path_plot = let
    # Load all data
    data_dir = datadir("sims_paths")
    output_dir = plotsdir("paths")
    
    all_files = filter(f -> endswith(f, ".jld2"), readdir(data_dir; join=true))
    isempty(all_files) && error("No .jld2 files found in $data_dir")

    grouped = Dict{Tuple{Float64,Float64},
        Dict{Int, Dict{Symbol, Vector{Tuple{Float64,Float64,Float64,Float64}}}}}()
    
    n_loaded = 0
    n_failed = 0

    println("Parsing $(length(all_files)) path files...")

    for fpath in all_files
        params = try
            parse_savename(basename(fpath))[2]
        catch e
            n_failed += 1
            continue
        end

        local U, init, j1, j2, path, s
        try
            U    = Float64(params["U"])
            init = String(params["init"])
            j1   = Float64(params["j1"])
            j2   = Float64(params["j2"])
            path = Int(params["path"])
            s    = Float64(params["s"])
        catch e
            n_failed += 1
            continue
        end

        local F_val, spins_mat, theta
        try
            jldopen(fpath, "r") do f
                F_val = f["F"]
                spins_mat = f["spins"]
                theta, _ = f["angles"]
            end
        catch e
            n_failed += 1
            continue
        end

        # Compute staggered magnetization
        ms_val = 4*spins_mat[1,3]*spins_mat[1,3]*cos(theta)

        # Determine phase: use init to identify sp4/sp8, then check final state for AFM/FM
        # Priority: if init is sp4 or sp8, use that; otherwise use determined phase
        phase_type = if init == "sp4"
            :sp4
        elseif init == "sp8"
            :sp8
        else
            # For other inits (fm, afm), determine from final state
            phase = determine_phase(spins_mat)
            if phase == :FM
                :A
            elseif phase == :AFM
                :AFM
            else
                :Unknown
            end
        end

        us_key = (U, s)
        haskey(grouped, us_key)               || (grouped[us_key] = Dict())
        haskey(grouped[us_key], path)         || (grouped[us_key][path] = Dict())
        haskey(grouped[us_key][path], phase_type) || (grouped[us_key][path][phase_type] = Tuple{Float64,Float64,Float64,Float64}[])

        push!(grouped[us_key][path][phase_type], (j1, j2, F_val, ms_val))
        n_loaded += 1
    end

    println("Loaded $n_loaded path files.")

    # Get the s=5.0 group and create its plot
    if !isempty(grouped)
        # Find the entry with s=5.0
        us_key = findfirst(k -> k[2] == 5.0, collect(keys(grouped)))
        if us_key === nothing
            us_key = first(keys(grouped))
        else
            us_key = collect(keys(grouped))[us_key]
        end
        U, s = us_key
        path_dict = grouped[us_key]
        
        println("Creating path plot for U=$U, s=$s")

        # Define phase type colors and markers
        # Note: Phase names: :FM, :AFM, :sp4, :sp8
        PHASE_COLORS = Dict(
            :A => PHASE_A_COLOR,
            :C => PHASE_C_COLOR,
            :G => PHASE_G_COLOR,
            :sp4 => PHASE_SP4_COLOR,
            :sp8 => PHASE_SP8_COLOR,
            :Unknown => RGB(0.45, 0.45, 0.45),
            # Fallbacks for raw phase names
            :FM => PHASE_A_COLOR,
            :AFM => PHASE_C_COLOR  # Will be mapped to C or G based on path
        )
        
        PHASE_MARKERS = Dict(
            :A => :circle,
            :C => :utriangle,
            :G => :dtriangle,
            :sp4 => :star5,
            :sp8 => :diamond,
            :Unknown => :cross,
            # Fallbacks for raw phase names
            :FM => :circle,
            :AFM => :utriangle  # Will be mapped to C or G based on path
        )
        alpha = 0.6
        
        PHASE_LABELS = Dict(
            :A => "A",
            :C => "C",
            :G => "G",
            :sp4 => "SP4",
            :sp8 => "SP8",
            :Unknown => "?",
            # Fallbacks for raw phase names
            :FM => "A",
            :AFM => "C/G"  # Will show as C or G in final plot
        )
        
        all_phases = sort(collect(reduce(union, keys(id) for (_, id) in path_dict)))
        
        subplots = map(1:3) do p
            if !haskey(path_dict, p)
                return plot(; title="path $p", legend=false,
                             xlabel="r", ylabel="F",
                             framestyle=:box, grid=false, minorticks=true,
                             background_color_inside=:grey95,
                             left_margin=-1Plots.mm, right_margin=1Plots.mm)
            end

            pts_in_path = [pt for (_, pts) in path_dict[p] for pt in pts]
            if isempty(pts_in_path)
                return plot(; title="path $p (empty)")
            end

            min_j1, max_j1 = extrema(pt[1] for pt in pts_in_path)
            min_j2, max_j2 = extrema(pt[2] for pt in pts_in_path)
            p_start = (min_j1, min_j2)
            p_stop  = (max_j1, max_j2)
            
            ylabel_str = (p == 1) ? L"4 \;\langle \mathbf{S}_{\mathrm{i},0} \cdot \mathbf{S}_{\mathrm{i},1} \rangle" : L"E_0/t"

            sp = plot(; title="path $p", xlabel=L"r", ylabel=ylabel_str,
                        legend=false, framestyle=:box,
                        grid=false, minorticks=true, 
                        left_margin=0Plots.mm, right_margin=2Plots.mm,
                        size=(187.2, 187.2))

            for phase_type in all_phases
                haskey(path_dict[p], phase_type) || continue
                
                current_pts = sort(path_dict[p][phase_type],
                                   by=pt -> begin
                                       delta_j1 = p_stop[1] - p_start[1]
                                       delta_j2 = p_stop[2] - p_start[2]
                                       if abs(delta_j1) > 1e-12
                                           (pt[1] - p_start[1]) / delta_j1
                                       elseif abs(delta_j2) > 1e-12
                                           (pt[2] - p_start[2]) / delta_j2
                                       else
                                           0.0
                                       end
                                   end)
                
                rs = [begin
                    delta_j1 = p_stop[1] - p_start[1]
                    delta_j2 = p_stop[2] - p_start[2]
                    if abs(delta_j1) > 1e-12
                        (pt[1] - p_start[1]) / delta_j1
                    elseif abs(delta_j2) > 1e-12
                        (pt[2] - p_start[2]) / delta_j2
                    else
                        0.0
                    end
                end for pt in current_pts]
                
                # Determine effective phase for coloring (map :AFM to :C or :G based on path)
                effective_phase = if phase_type == :AFM
                    if p == 1
                        :C  # Default to C for path 1 (will split manually below)
                    elseif p == 2
                        :C  # Path 2 uses C-type colors
                    elseif p == 3
                        :G  # Path 3 uses G-type colors
                    else
                        :C  # Fallback
                    end
                else
                    phase_type  # Use original type for FM (:A), sp4, sp8, or other phases
                end
                
                # For path 1, split AFM at r=0.5: left side is C, right side is G
                if p == 1 && phase_type == :AFM
                    left_indices = findall(r -> r <= 0.5, rs)
                    right_indices = findall(r -> r >= 0.5, rs)
                    
                    # Plot left side (C-type)
                    if !isempty(left_indices)
                        ms_vals_left = [current_pts[i][4] for i in left_indices]
                        rs_left = rs[left_indices]
                        plot!(sp, rs_left, ms_vals_left;
                              label="", color=PHASE_COLORS[:C],
                              linestyle=:dot, linewidth=0.94,
                              marker=PHASE_MARKERS[:C], markersize=3.12,
                              markeralpha=alpha, linealpha=alpha, markerstrokewidth=0.0)
                    end
                    
                    # Plot right side (G-type)
                    if !isempty(right_indices)
                        ms_vals_right = [current_pts[i][4] for i in right_indices]
                        rs_right = rs[right_indices]
                        plot!(sp, rs_right, ms_vals_right;
                              label="", color=PHASE_COLORS[:G],
                              linestyle=:dot, linewidth=0.94,
                              marker=PHASE_MARKERS[:G], markersize=3.12,
                              markeralpha=alpha, linealpha=alpha, markerstrokewidth=0.0)
                    end
                else
                    # For non-AFM or paths 2,3 with AFM: use effective_phase colors
                    if p == 1
                        ms_vals = [pt[4] for pt in current_pts]
                        plot!(sp, rs, ms_vals;
                              label="", color=PHASE_COLORS[effective_phase],
                              linestyle=:dot, linewidth=0.94,
                              marker=PHASE_MARKERS[effective_phase], markersize=3.12,
                              markeralpha=alpha, linealpha=alpha, markerstrokewidth=0.0)
                    else
                        Fs = [pt[3] for pt in current_pts]
                        plot!(sp, rs, Fs;
                              label="", color=PHASE_COLORS[effective_phase],
                              marker=PHASE_MARKERS[effective_phase], markersize=3.12,
                              markeralpha=alpha, linealpha=alpha,
                              linewidth=0.94, markerstrokewidth=0.0)
                    end
                end
            end
            
            xlims!(sp, 0, 1)

            if p == 1
                vline!(sp, [0.5], color=:gray, linestyle=:dot, linewidth=0.75, label="")
                label_y = 0.0
                annotate!(sp, [(0.25, label_y, text(L"\theta=0", 8, :center, :black)),
                               (0.75, label_y, text(L"\theta=\pi", 8, :center, :black))])
            end

            sp
        end

        legend_panel = plot(framestyle=:none, xlims=(0,1), ylims=(0,1),
                            legend=false, ticks=nothing, grid=false,
                            left_margin=0Plots.mm, right_margin=1Plots.mm,
                            top_margin=0Plots.mm, bottom_margin=0Plots.mm)

        # Show all phases that appear in the paths (convert :AFM to actual types for display)
        phases_to_show = sort(collect(reduce(union, keys(id) for (_, id) in path_dict)))
        
        # Map :AFM to display phases based on what appears in the data, keep sp4/sp8
        display_phases = Symbol[]
        for phase in phases_to_show
            if phase == :AFM
                push!(display_phases, :C)
                push!(display_phases, :G)
            elseif phase == :A
                push!(display_phases, :A)
            elseif phase == :sp4
                push!(display_phases, :sp4)
            elseif phase == :sp8
                push!(display_phases, :sp8)
            else
                push!(display_phases, phase)
            end
        end
        display_phases = unique(sort(display_phases))
        
        if !isempty(display_phases)
            N = length(display_phases)
            ys = N > 1 ? collect(range(0.9, 0.1, length=N)) : [0.5]
            text_offset = 0.07

            for (i, phase_type) in enumerate(display_phases)
                yc = ys[i]
                scatter!(legend_panel, [0.5], [yc];
                         color=PHASE_COLORS[phase_type], marker=PHASE_MARKERS[phase_type],
                         markersize=3.74, markerstrokewidth=0.0, label="", markeralpha=alpha, linealpha=alpha)
                annotate!(legend_panel, 0.5, yc - text_offset, text(PHASE_LABELS[phase_type], :center, 6))
            end
        end

        fig = plot(subplots..., legend_panel;
                   layout=grid(1, 4, widths=[1/3.05, 1/3.05, 1/3.05, 0.05/3.05]),
                   size=(592.77, 187.2),
                   plot_titlefontsize=13,
                   left_margin=[3Plots.mm 0Plots.mm 0Plots.mm 0Plots.mm],
                   right_margin=1Plots.mm,
                   bottom_margin=0Plots.mm,
                   top_margin=2Plots.mm)
        
        fig
    end
end

println("Combining plots vertically...")
# Add labels to individual plots before combining
# annotate!(phase_plot, (-0.28, 0.96, text("(a)", 18, :left, :black, :bold)), subplot=1)
# annotate!(path_plot, (-0.39, 0.85, text("(b)", 18, :left, :black, :bold)), subplot=1)

# Combine the two plots vertically
final_fig = plot(
    phase_plot,
    path_plot,
    layout=grid(2, 1, heights=[0.5, 0.5]),
    size=(FIGURE_WIDTH_PX, 700 * FIGURE_WIDTH_PX / 950),
    dpi=FIGURE_DPI
)

# Save the combined figure
output_file = plotsdir("phasediagram.pdf")
savefig(final_fig, output_file)
println("Saved combined figure to $output_file")
