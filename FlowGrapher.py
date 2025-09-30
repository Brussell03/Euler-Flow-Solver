import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import re
import matplotlib.cm as cm # For colormaps
import scienceplots

def read_grid_data(filepath):
    with open(filepath, 'r') as f:
        lines = f.readlines() # Read all lines at once

    # Line 1: Dimensions
    width, height = map(int, lines[0].strip().split())

    # Lines 2 to height+1: X data
    x_data_rows = []
    for i in range(1, height + 1):
        row = list(map(float, lines[i].strip().split()))
        x_data_rows.append(row)
    x_data = np.array(x_data_rows)

    # Remaining lines: Y data
    y_data_rows = []
    for i in range(height + 1, 2 * height + 1):
        row = list(map(float, lines[i].strip().split()))
        y_data_rows.append(row)
    y_data = np.array(y_data_rows)

    return width, height, x_data, y_data

def read_solution_data(filepath):
    title = None
    variables = []
    zone_info = {}
    header_line_count = 0
    data_start_line = -1

    try:
        with open(filepath, 'r') as f:
            for i, line in enumerate(f):
                line_stripped = line.strip()
                if not line_stripped:  # Skip empty lines
                    continue

                # Use upper case for case-insensitive matching of keywords
                line_upper = line_stripped.upper()

                if line_upper.startswith("TITLE"):
                    # Extract content within the first pair of double quotes
                    match = re.search(r'TITLE\s*=\s*"(.*)"', line_stripped, re.IGNORECASE)
                    if match:
                        title = match.group(1)
                    header_line_count += 1
                elif line_upper.startswith("VARIABLES"):
                    # Extract comma-separated quoted variable names
                    match = re.search(r'VARIABLES\s*=\s*(.*)', line_stripped, re.IGNORECASE)
                    if match:
                        var_str = match.group(1)
                        # Split by comma, strip whitespace and quotes
                        variables = [var.strip().strip('"') for var in var_str.split(',')]
                    header_line_count += 1
                elif line_upper.startswith("ZONE"):
                    # Basic ZONE line parsing - expects KEY=VALUE or KEY="VALUE" pairs
                    zone_str = line_stripped  # Keep original case for values
                    # Find all key=value pairs (handles quoted values)
                    # Regex: Match KEY = optionally quoted VALUE, separated by commas
                    # (\w+)\s*=\s*(?:"([^"]*)"|([^",\s]+))
                    # Group 1: Key, Group 2: Quoted value, Group 3: Unquoted value
                    pattern = r'([A-Z]+)\s*=\s*(?:"([^"]*)"|([^",\s]+))'
                    matches = re.findall(pattern, zone_str, re.IGNORECASE)
                    for key, quoted_val, unquoted_val in matches:
                        # Use the value that was captured (quoted or unquoted)
                        value = quoted_val if quoted_val else unquoted_val
                        # Try converting known numeric params (I, J, K) to int
                        if key.upper() in ['I', 'J', 'K']:
                            try:
                                zone_info[key.upper()] = int(value)
                            except (ValueError, TypeError):
                                zone_info[key.upper()] = value  # Keep as string if conversion fails
                        else:
                            zone_info[key.upper()] = value  # Store others as string (like T, F)

                    # --- Crucial Check ---
                    if zone_info.get("F") != "POINT":
                        raise ValueError(f"Unsupported ZONE format: Expected F=POINT, found F={zone_info.get('F')}")

                    header_line_count += 1
                    data_start_line = i + 1  # Data starts on the next line
                    break  # Stop processing headers after ZONE line

                # If it's not TITLE, VARIABLES, or ZONE, assume it's still header
                # or potentially unexpected content before the first data line.
                # If ZONE wasn't found yet, increment header count.
                elif data_start_line == -1:
                    header_line_count += 1

        if data_start_line == -1 or not variables:
            raise ValueError("File reading stopped before finding a ZONE line or VARIABLES line.")

        # Now read the data using pandas
        print(f"Reading data starting from line {data_start_line}...")
        data = pd.read_csv(
            filepath,
            skiprows=data_start_line,  # Skip the header lines we already processed
            delim_whitespace=True,  # Data columns separated by spaces
            header=None,  # The data block itself has no header row
            names=variables,  # Use names found in the VARIABLES line
            low_memory=False  # Can sometimes help with large files or mixed types
        )

        return title, variables, zone_info, data, header_line_count

    except FileNotFoundError:
        print(f"Error: File not found at '{filepath}'")
        raise
    except ValueError as ve:
        print(f"Error processing Tecplot file structure: {ve}")
        raise
    except Exception as e:
        print(f"An error occurred while reading the data with Pandas: {e}")
        raise

def visualize_grid(dimX, dimY):
    grid_width, grid_height, x_points, y_points = read_grid_data('FlowData/xy_elp_dim_' + str(dimX) + '_' + str(dimY) + '.dat')
    print(f"Plotting grid with dimensions: iMax={grid_width}, jMax={grid_height}")
    plt.figure(figsize=(10, 5)) # Adjusted figure size slightly

    # Plot lines of constant j (rows)
    for j in range(grid_height):
        plt.plot(x_points[j, :], y_points[j, :], 'b-', linewidth=0.8)

    # Plot lines of constant i (columns)
    for i in range(grid_width):
        plt.plot(x_points[:, i], y_points[:, i], 'b-', linewidth=0.8)

    plt.xlabel('x')
    plt.ylabel('y')
    plt.title(f'Structured Grid ({grid_width}x{grid_height})')
    plt.grid(True)
    ax = plt.gca()
    ax.set_aspect('equal', adjustable='box') # Make aspect ratio equal
    plt.tight_layout() # Adjust layout
    plt.savefig('img/grid_dim_' + str(dimX) + '_' + str(dimY) + '.png', dpi=96 * 2)


### Input Solved Flow Characteristics
mach_list = [3, 5, 7] # Mach 0.#
dimX_list = [51, 101, 201]
dimY_list = [11, 21, 41]


for i in range(len(dimX_list)):
    dimX = dimX_list[i]
    dimY = dimY_list[i]
    visualize_grid(dimX, dimY)

    for j in range(len(mach_list)):
        mach = mach_list[j]

        # Load Data
        try:
            grid_width, grid_height, x_points, y_points = read_grid_data('FlowData/xy_elp_dim_' + str(dimX) + '_' + str(dimY) + '.dat')
            res_data = pd.read_csv('FlowData/res_M_0_' + str(mach) + '_dim_' + str(dimX) + '_' + str(dimY) + '.csv')
            frc_data = pd.read_csv('FlowData/frc_M_0_' + str(mach) + '_dim_' + str(dimX) + '_' + str(dimY) + '.csv')

            print(f"\nSuccessfully read data:")
            print(f"Width: {grid_width}")
            print(f"Height: {grid_height}")
            print("Shape:", x_points.shape)
            print("Shape:", y_points.shape)

            title, variables, zone_info, data_df, num_header_lines = read_solution_data('FlowData/soln_M_0_' + str(mach) + '_dim_' + str(dimX) + '_' + str(dimY) + '.plt')

            print("\n--- Successfully Read File ---")
            print(f"Title: {title}")
            print(f"Variables: {variables}")
            print(f"Zone Info: {zone_info}")

        except IOError:
            print("Error: Could not find grid and/or solution file.")
            continue

        jMax, iMax = int(zone_info['Y']), int(zone_info['X'])

        # Create the contour plot
        fig, ax = plt.subplots(figsize=(10, 6)) # Adjust figure size if needed

        # Use contourf for filled contours. Choose a colormap (e.g., 'viridis', 'jet', 'coolwarm')
        # levels determines the number of contour levels. More levels = smoother plot.
        num_levels = 100
        X_grid = data_df['X'].values.reshape((iMax, jMax), order='F')
        Y_grid = data_df['Y'].values.reshape((iMax, jMax), order='F')
        Z_grid = data_df['Mach'].values.reshape((iMax, jMax), order='F')
        contourf_plot = ax.contourf(X_grid, Y_grid, Z_grid, levels=num_levels, cmap=cm.viridis)

        # Add a colorbar to show the mapping between colors and values
        cbar = fig.colorbar(contourf_plot, ax=ax)
        cbar.set_label('Mach') # Label the colorbar

        # # Plot lines of constant j (rows)
        # for j in range(jMax):
        #     ax.plot(x_points[j, :], y_points[j, :], 'gray', linewidth=0.5, alpha=0.5)
        #
        # # Plot lines of constant i (columns)
        # for i in range(iMax):
        #     ax.plot(x_points[:, i], y_points[:, i], 'gray', linewidth=0.5, alpha=0.5)

        # Set plot labels and title
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_title(f'Mach Contours (M = 0.{mach}, {grid_width}x{grid_height})')

        # Set aspect ratio to 'equal' to avoid spatial distortion
        ax.set_aspect('equal', adjustable='box')

        # Display the plot
        plt.tight_layout() # Adjust layout to prevent labels overlapping
        plt.savefig('img/contour_M_0_' + str(mach) + '_dim_' + str(dimX) + '_' + str(dimY) + '.png', dpi=96 * 2)


        plt.figure()
        # # Plot Residual
        # plt.figure(figsize=(1920/96, 1080/96), dpi=96)
        #
        plt.plot(res_data['iter'], res_data['rho'],   label='$\\rho$')
        plt.plot(res_data['iter'], res_data['rho_u'], label='$\\rho{}u$')
        plt.plot(res_data['iter'], res_data['rho_v'], label='$\\rho{}v$')
        plt.plot(res_data['iter'], res_data['rho_e'], label='$\\rho{}E$')

        plt.plot(res_data['iter'], res_data['err_rho'],   label='$\\rho$ Error',    linestyle='dashdot')
        plt.plot(res_data['iter'], res_data['err_rho_u'], label='$\\rho{}u$ Error', linestyle='dashdot')
        plt.plot(res_data['iter'], res_data['err_rho_v'], label='$\\rho{}v$ Error', linestyle='dashdot')
        plt.plot(res_data['iter'], res_data['err_rho_e'], label='$\\rho{}E$ Error', linestyle='dashdot')

        plt.yscale('log')
        plt.title('$R_{ij} - D_{ij}$ & Respective Error vs. Iteration Number (M = 0.'+ str(mach) + ', ' + str(grid_width) + 'x' + str(grid_height) + ')')
        plt.xlabel('Iteration Number')
        plt.ylabel('Residual')
        plt.legend()
        plt.grid()
        plt.savefig('img/res_M_0_' + str(mach) + '_dim_' + str(dimX) + '_' + str(dimY) + '.png', dpi=96 * 2)

        plt.figure()
        # Plot Force
        plt.plot(frc_data['dist'], frc_data['fp_x'], label='$F_{px}$')
        plt.plot(frc_data['dist'], frc_data['fp_y'], label='$F_{py}$')
        plt.title(f'Pressure Force on the Bottom Wall (M = 0.{mach}, {grid_width}x{grid_height})')
        plt.xlabel('$x$-distance')
        plt.ylabel('Pressure Force')
        plt.legend()
        plt.grid()
        plt.savefig('img/frc_M_0_' + str(mach) + '_dim_' + str(dimX) + '_' + str(dimY) + '.png', dpi=96 * 2)
        plt.show()