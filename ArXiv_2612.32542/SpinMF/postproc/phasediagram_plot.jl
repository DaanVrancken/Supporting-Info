using DrWatson
@quickactivate

using HubbardTN, TensorKit, MPSKit
using JLD2, Plots, Colors

# 1. Helper function to determine the magnetic phase
function determine_phase(spins::Matrix{Float64})
    # spins is an Nx3 matrix. We only care about the z-component (3rd column)
    sz = spins[:, 3]
    
    # Filter out numerical noise
    sz_clean = filter(x -> abs(x) > 1e-4, sz)
    
    if isempty(sz_clean)
        return :Unknown
    end
    
    # If all spins point in the same direction, it's Ferromagnetic (FM)
    if all(sz_clean .> 0) || all(sz_clean .< 0)
        return :FM
    else
        return :AFM
    end
end

# 2. Main function to process data and plot
function plot_phase_diagrams(directory::String)
    # Find all .jld2 files in the target directory
    files = filter(f -> endswith(f, ".jld2"), readdir(directory, join=true))
    
    # Dictionary to store the lowest Free Energy (F) and phase for each (U, j1, j2)
    data = Dict{Float64, Dict{Tuple{Float64, Float64}, Tuple{Float64, Symbol}}}()

    n_failed = 0
    println("Parsing $(length(files)) files...")
    
    for fpath in files
        # DrWatson's parse_savename returns (prefix, params_dict, suffix)
        params = try
            parse_savename(basename(fpath))[2]
        catch e
            @warn "Could not parse filename: $(basename(fpath)): $e"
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
            @warn "Missing/wrong params in $(basename(fpath)): $e"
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

    if n_failed > 0
        println("Skipped $n_failed files due to parsing errors.")
    end

    # 3. Build individual plots and collect them for the combined panel
    # Returns a Dict mapping U => individual plot handle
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
        
        # 4. Sort points to draw a connected line
        sort!(boundary_points, by = x -> (x[1], -x[2]))
        
        b_j1 = [p[1] for p in boundary_points]
        b_j2 = [p[2] for p in boundary_points]
        err_j1 = [p[3] for p in boundary_points]
        err_j2 = [p[4] for p in boundary_points]
        
        # 5. Plotting
        min_j1, max_j1 = minimum(j1_vals), maximum(j1_vals)
        min_j2, max_j2 = minimum(j2_vals), maximum(j2_vals)
        
        # Adjusting limits slightly to account for extrapolated points
        plot_max_j1 = max(max_j1, maximum(b_j1))
        plot_max_j2 = max(max_j2, maximum(b_j2))

        p = plot(xlabel="J/t", ylabel="J'/t", 
                 xlims=(0.0, 1.0), ylims=(0.0, 1.0),
                 legend=:topright, framestyle=:box,
                 size = (300, 300),
                 left_margin   = -1Plots.mm,
                 right_margin  = 1Plots.mm,)
        
        annotate!(((0.97, 0.07), text("U = $(Int(U))t", :right, 14)))
        
        # Find intersection of curve and j2 = 0.5 * j1
        j1_cross = plot_max_j1 # Default to max if no intersection is found
        for i in 1:(length(b_j1)-1)
            # Distance from the diagonal line
            d1 = b_j2[i] - 0.5 * b_j1[i]
            d2 = b_j2[i+1] - 0.5 * b_j1[i+1]
            
            # If the sign changes, the line has been crossed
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
            if x < j1_cross - 1e-5 # Keep points strictly before the cross
                push!(diag_j1, x)
            end
        end
        push!(diag_j1, j1_cross) # Cap the line exactly at the intersection
        diag_j2 = 0.5 .* diag_j1

        # Color regions
        cross_idx = findfirst(x -> x >= j1_cross - 1e-5, b_j1)
        if cross_idx === nothing; cross_idx = 1; end
        # --- BLUE region: above the main boundary (boundary curve + top of plot box) ---
        blue_poly_j1 = vcat(b_j1, reverse(b_j1), [b_j1[1]])
        blue_poly_j2 = vcat(b_j2, fill(plot_max_j2, length(b_j2)), [b_j2[1]])
        plot!(p, Shape(blue_poly_j1, blue_poly_j2), fillalpha=0.3, color=:blue, linecolor=:transparent, label="")

        # --- RED region: below main boundary, above diagonal, right of j1_cross ---
        cross_idx = findfirst(x -> x >= j1_cross - 1e-5, b_j1)
        if cross_idx === nothing; cross_idx = 1; end

        red_j1 = vcat(diag_j1, b_j1[cross_idx:end], [1.0])
        red_j2 = vcat(diag_j2, b_j2[cross_idx:end], [0.0])
        plot!(p, Shape(red_j1, red_j2), fillalpha=0.3, color=:red, linecolor=:transparent, label="")

        # --- OLIVE/DARK region: triangle between diagonal and boundary near origin ---
        olive_j1 = vcat(diag_j1, reverse(b_j1[1:cross_idx]), [0.0])
        olive_j2 = vcat(diag_j2, reverse(b_j2[1:cross_idx]), [1.0])
        plot!(p, Shape(olive_j1, olive_j2), fillalpha=0.3, color=:olive, linecolor=:transparent, label="")

        # Draw boundaries
        plot!(p, b_j1, b_j2, color=:black, linewidth=2, label="")
        scatter!(p, b_j1, b_j2, xerror=err_j1, yerror=err_j2, 
                 color=:black, markersize=4, label="")

        plot!(p, diag_j1, diag_j2, color=:black, linewidth=2, label="")
        scatter!(p, diag_j1[1:end-1], diag_j2[1:end-1], color=:black, markersize=4, label="")

        # Plot paths
        if any(k -> k[1] == U, keys(start_end_points))
            for k in keys(start_end_points)
                if k[1] == U
                    start, stop = start_end_points[k]
                    x = [start[1], stop[1]]
                    y = [start[2], stop[2]]
                    plot!(p, x, y, ls=:dot, label="", color=:white, linewidth=2)
                    annotate!(p, stop[1]+0.02, stop[2]+0.005, text("$(k[2])", :left, 12, :white))
                end
            end
        end

        # Save individual plot
        filename = plotsdir("PhaseDiagram_U_$(U).pdf")
        savefig(p, filename)
        println("Saved plot to $filename")

        individual_plots[U] = p
    end

    # 6. Assemble the three panels into a single horizontal figure
    if length(individual_plots) >= 1
        sorted_Us = sort(collect(keys(individual_plots)))
        panels = [individual_plots[U] for U in sorted_Us]

        # Suppress y-axis label and tick labels on all but the leftmost panel
        for (i, U) in enumerate(sorted_Us)
            p_panel = individual_plots[U]
            if i > 1
                plot!(p_panel, ylabel="", yformatter=_->"")
            end
        end

        # 7. Build a narrow legend-only panel as the rightmost subplot.
        #    Each entry: colour swatch (filled rectangle) above a letter label,
        #    matching the format requested:
        #      [swatch]
        #      A
        #      [swatch]
        #      C
        #      [swatch]
        #      G
        legend_panel = plot(framestyle=:none, xlims=(0,1), ylims=(0,1),
                            legend=false, ticks=nothing, grid=false,
                            left_margin=0Plots.mm, right_margin=2Plots.mm,
                            top_margin=0Plots.mm, bottom_margin=0Plots.mm)

        # (color, letter) pairs top-to-bottom
        entries = [(:blue, "A"), (:olive, "C"), (:red, "G")]
        # Evenly distribute 3 entries in the vertical range [0.15, 0.85]
        ys     = [0.78, 0.50, 0.22].-0.05   # centre y of each entry
        box_w  = 0.40                  # swatch width  (in axis units 0–1)
        box_h  = 0.10                  # swatch height
        x_left = 0.10                  # left edge of swatch

        for ((col, letter), yc) in zip(entries, ys)
            # Colour swatch
            plot!(legend_panel,
                  Shape([x_left, x_left+box_w, x_left+box_w, x_left],
                        [yc, yc, yc+box_h, yc+box_h]),
                  fillalpha=0.3, color=col, linecolor=:transparent,
                  left_margin   = 0Plots.mm,
                  right_margin  = 0Plots.mm,)
            # Letter label just below the swatch
            annotate!(legend_panel, x_left + box_w/2, yc - 0.06,
                      text(letter, :center, 12))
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

        combined_filename = plotsdir("phasediagram.pdf")
        savefig(combined, combined_filename)
        println("Saved combined panel plot to $combined_filename")
    end
end

# Run the function
plot_phase_diagrams(datadir("sims_phasediagram"))