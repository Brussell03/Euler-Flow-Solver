#include <iostream>
#include <vector>
#include <fstream>
#include <string>
#include <cmath>
#include <chrono>
#include <numeric>
#include <algorithm>
#include <iomanip>
#include <stdexcept>
#include <limits>

// Gas Properties
const double gamma = 1.4;
const double gamm1 = 0.4; // gamma - 1
const double over_gamma = 1.0 / gamma;
const double over_gamm1 = 1.0 / gamm1; // 1 / (gamma - 1)
const double over_gtgm1 = 1.0 / (gamma * gamm1); // 1 / (gamma * (gamma - 1))
const double gamma_over_gamm1 = gamma / gamm1;

// Reference Values
const double l_ref = 1.0; // reference length, 1 m
const double R_ref = 287.0; // reference specific gas constant for air, J/(kg*K)
const double T_ref = 298.0; // reference temperature, K
const double a_ref = std::sqrt(gamma * R_ref * T_ref); // reference speed of sound, m/s
const double cv_ref = R_ref / gamm1; // reference specific heat capacity at constant volume, J/(kg*K)

// Freestream Conditions
const double p_inf = 1.0 / gamma; // freestream static pressure (non-dim)

// Input Parameters
const int max_iter = 45000; // maximum number of RK4 iterations
const double nu2 = 0.4; // second-order switch magnitude
const double nu4 = 0.006; // fourth-order switch magnitude
const double p_exit = 0.8 * p_inf; // exit pressure
const double inlet_aoa = 0.0; // inlet angle of attack (radians)
const double res_tol = 1.0e-8; // maximum residual tolerance
const double cfl = 1.0; // Courant–Friedrichs–Lewy number

namespace InputParams {
    const int max_iter = 100000; // Maximum iterations for elliptic solver
    const double mach_inf = 0.3; // freestream mach number
    const int in_max = 51;      // Number of nodes in x-direction
    const int jn_max = 11;       // Number of nodes in y-direction
    const double bump_height = 0.12;       // Height of bump
    const double tol = 1.0e-9;      // Tolerance for elliptic solver convergence
    const std::vector<double> x_bounds = {0.0, 5.0}; // Physical domain x-limits
    const std::vector<double> y_bounds = {0.0, 1.0}; // Physical domain y-limits
    const std::vector<double> fn_bounds = {2.0, 3.0}; // x-limits where boundary functions apply
    const bool save_alg = true;  // Save algebraic grid flag
    const bool save_elp = true;  // Save elliptic grid flag
    const std::string alg_path = "FlowData/xy_alg_dim_51_11.dat"; // Path for algebraic grid output
    const std::string elp_path = "FlowData/xy_elp_dim_51_11.dat"; // Path for elliptic grid output
}


// Output Paths
const std::string plt_str = "FlowData/soln_M_0_3_dim_51_11.plt";
const std::string res_str = "FlowData/res_M_0_3_dim_51_11.csv";
const std::string frc_str = "FlowData/frc_M_0_3_dim_51_11.csv";

// Grid Generation

// Grid Variables
struct GridData {
    std::vector<std::vector<double>> xi; // Computational grid coordinates
    std::vector<std::vector<double>> et;
    std::vector<std::vector<double>> xn; // Physical grid coordinates
    std::vector<std::vector<double>> yn;

    // Domain parameters derived from bounds
    double yn_min = InputParams::y_bounds[0];
    double yn_max = InputParams::y_bounds[1];
    double fn_beg = InputParams::fn_bounds[0];
    double fn_end = InputParams::fn_bounds[1];
    double xn_min = InputParams::x_bounds[0];
    double xn_max = InputParams::x_bounds[1];

    // Grid dimensions
    int rows = InputParams::jn_max; // Corresponds to jn
    int cols = InputParams::in_max; // Corresponds to in
};

const double pi = 3.14159265358979323846;

// Boundary functions
double y_top(double x) {
    return InputParams::y_bounds[1] - InputParams::bump_height * std::sin(pi * (x - InputParams::fn_bounds[0]) / (InputParams::fn_bounds[1] - InputParams::fn_bounds[0]));
}

double yp_top(double x) {
    return -InputParams::bump_height * pi / (InputParams::fn_bounds[1] - InputParams::fn_bounds[0]) * std::cos(pi * (x - InputParams::fn_bounds[0]) / (InputParams::fn_bounds[1] - InputParams::fn_bounds[0]));
}

double y_btm(double x) {
    return InputParams::bump_height * std::sin(pi * (x - InputParams::fn_bounds[0]));
}

double yp_btm(double x) {
    return InputParams::bump_height * pi / (InputParams::fn_bounds[1] - InputParams::fn_bounds[0]) * std::cos(pi * (x - InputParams::fn_bounds[0]));
}

// Allocation function
void allocate_grids(GridData& grid) {
    grid.xi.resize(grid.rows, std::vector<double>(grid.cols, 0.0));
    grid.et.resize(grid.rows, std::vector<double>(grid.cols, 0.0));
    grid.xn.resize(grid.rows, std::vector<double>(grid.cols, 0.0));
    grid.yn.resize(grid.rows, std::vector<double>(grid.cols, 0.0));
    std::cout << "Grid memory allocated: (" << grid.rows << " x " << grid.cols << ")" << std::endl;
}

// Algebraic grid generation
void algebraic_grid(GridData& grid) {
    auto start_time = std::chrono::high_resolution_clock::now();

    std::cout << "Starting algebraic grid generation..." << std::endl;

    for (int j = 0; j < grid.rows; ++j) {
        for (int i = 0; i < grid.cols; ++i) {

            // Map from computational index (i, j) to computational coordinates (xi, et)
            grid.xi[j][i] = static_cast<double>(i) / static_cast<double>(grid.cols - 1);
            grid.et[j][i] = static_cast<double>(j) / static_cast<double>(grid.rows - 1);

            // Map from computational coordinates (xi, et) to physical coordinates (xn, yn)
            grid.xn[j][i] = grid.xn_min + grid.xi[j][i] * (grid.xn_max - grid.xn_min);

            // Determine yn based on whether xn is within the function application bounds
            if ((grid.xn[j][i] < grid.fn_beg) || (grid.xn[j][i] > grid.fn_end)) {
                // Linear interpolation between y_min and y_max
                grid.yn[j][i] = grid.yn_min + grid.et[j][i] * (grid.yn_max - grid.yn_min);
            } else {
                // Interpolate between bottom and top boundary functions
                double y_bottom = y_btm(grid.xn[j][i]);
                double y_top_val = y_top(grid.xn[j][i]);
                grid.yn[j][i] = y_bottom + grid.et[j][i] * (y_top_val - y_bottom);
            }
        }
    }

    // Optionally save the algebraic grid
    if (InputParams::save_alg) {
        std::cout << "Saving algebraic grid to: " << InputParams::alg_path << std::endl;
        std::ofstream outFile(InputParams::alg_path);
        if (outFile.is_open()) {
            outFile << std::fixed << std::setprecision(10); // Set precision for output
            outFile << grid.cols << " " << grid.rows << std::endl; // Write dimensions (in_max, jn_max)

            // Write xn coordinates (row by row)
            for (int j = 0; j < grid.rows; ++j) {
                for (int i = 0; i < grid.cols; ++i) {
                    outFile << grid.xn[j][i] << (i == grid.cols - 1 ? "" : " ");
                }
                outFile << std::endl;
            }

            // Write yn coordinates (row by row)
             for (int j = 0; j < grid.rows; ++j) {
                for (int i = 0; i < grid.cols; ++i) {
                    outFile << grid.yn[j][i] << (i == grid.cols - 1 ? "" : " ");
                }
                outFile << std::endl;
            }
            outFile.close();
            std::cout << "Algebraic grid saved successfully." << std::endl;
        } else {
            std::cerr << "Error: Unable to open file for writing algebraic grid: " << InputParams::alg_path << std::endl;
        }
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> duration = end_time - start_time;
    std::cout << "Algebraic grid generation took " << duration.count() << " seconds." << std::endl;
}

// Helper function to calculate the maximum absolute difference between two 2D vectors
double max_abs_diff(const std::vector<std::vector<double>>& vec1, const std::vector<std::vector<double>>& vec2) {
    double max_diff = 0.0;
    if (vec1.empty() || vec1.size() != vec2.size() || vec1[0].size() != vec2[0].size()) {
        return std::numeric_limits<double>::infinity(); // Indicate error or incompatible sizes
    }
    for (size_t j = 0; j < vec1.size(); ++j) {
        for (size_t i = 0; i < vec1[0].size(); ++i) {
            max_diff = std::max(max_diff, std::abs(vec1[j][i] - vec2[j][i]));
        }
    }
    return max_diff;
}


// Elliptic grid generation
void elliptic_grid(GridData& grid) {
    auto start_time = std::chrono::high_resolution_clock::now();
    std::cout << "Starting elliptic grid generation..." << std::endl;

    std::vector<std::vector<double>> xn_new = grid.xn;
    std::vector<std::vector<double>> yn_new = grid.yn;

    // Grid steps in computational space
    double d_xi = (grid.cols > 1) ? grid.xi[0][1] - grid.xi[0][0] : 1.0;
    double d_et = (grid.rows > 1) ? grid.et[1][0] - grid.et[0][0] : 1.0;

    double d_xi_sq = d_xi * d_xi;
    double d_et_sq = d_et * d_et;
    double two_d_xi_d_et = 2.0 * d_xi * d_et;

    int iter = 0;
    for (iter = 0; iter < InputParams::max_iter; ++iter) {
        // --- Update Interior Points using Gauss-Seidel ---
        for (int j = 1; j < grid.rows - 1; ++j) { // Loop j from 1 to jn_max-2
            for (int i = 1; i < grid.cols - 1; ++i) { // Loop i from 1 to in_max-2

                // Calculate derivatives using central differences on the *current* grid (xn, yn)
                double x_xi = (grid.xn[j][i+1] - grid.xn[j][i-1]) / (2.0 * d_xi);
                double y_xi = (grid.yn[j][i+1] - grid.yn[j][i-1]) / (2.0 * d_xi);
                double x_et = (grid.xn[j+1][i] - grid.xn[j-1][i]) / (2.0 * d_et);
                double y_et = (grid.yn[j+1][i] - grid.yn[j-1][i]) / (2.0 * d_et);

                // Calculate elliptic coefficients alpha, beta, gamma
                double alp = x_et * x_et + y_et * y_et; // alpha = x_eta^2 + y_eta^2
                double bet = x_xi * x_et + y_xi * y_et; // beta  = x_xi*x_eta + y_xi*y_eta
                double gam = x_xi * x_xi + y_xi * y_xi; // gamma = x_xi^2 + y_xi^2

                // Check for denominator close to zero
                double denom = 2.0 * (d_xi_sq * gam + d_et_sq * alp);
                if (std::abs(denom) < std::numeric_limits<double>::epsilon()) {
                     std::cerr << "Warning: Denominator near zero at (i=" << i << ", j=" << j << "). Skipping update." << std::endl;
                     continue; // Skip update for this point to avoid division by zero
                }

                // Calculate coefficients for the finite difference
                double C1 = d_xi_sq * d_et_sq / denom;
                double C2 = alp / d_xi_sq;
                double C3 = bet / two_d_xi_d_et;
                double C4 = gam / d_et_sq;

                // Update xn_new using Gauss-Seidel
                 xn_new[j][i] = C1 * (
                                C2 * (xn_new[j][i+1] + xn_new[j][i-1]) +
                                C4 * (xn_new[j+1][i] + xn_new[j-1][i]) -
                                C3 * (xn_new[j+1][i+1] - xn_new[j+1][i-1] - xn_new[j-1][i+1] + xn_new[j-1][i-1])
                               );

                // Update yn_new using Gauss-Seidel
                 yn_new[j][i] = C1 * (
                                C2 * (yn_new[j][i+1] + yn_new[j][i-1]) +
                                C4 * (yn_new[j+1][i] + yn_new[j-1][i]) -
                                C3 * (yn_new[j+1][i+1] - yn_new[j+1][i-1] - yn_new[j-1][i+1] + yn_new[j-1][i-1])
                               );
            }
        }

        // Apply Boundary Conditions
        // Apply Neumann/Dirichlet conditions along j=0 (bottom) and j=rows-1 (top) boundaries
        for (int i = 0; i < grid.cols; ++i) {
            
            if ((grid.xn[0][i] < grid.fn_beg) || (grid.xn[0][i] > grid.fn_end)) {

                // Handle edges i=0 and i=cols-1
                if (grid.rows > 1) {
                   xn_new[0][i] = xn_new[1][i];
                   xn_new[grid.rows - 1][i] = xn_new[grid.rows - 2][i];
                }
            } else {
                 if (grid.rows > 1) {
                    double current_x_bottom = grid.xn[0][i];
                    double current_x_top = grid.xn[grid.rows - 1][i];

                    // Update xn using Neumann condition
                    xn_new[0][i] = xn_new[1][i] + d_et * yp_btm(current_x_bottom);
                    xn_new[grid.rows - 1][i] = xn_new[grid.rows - 2][i] - d_et * yp_top(current_x_top);

                    // Update yn using Dirichlet condition
                    yn_new[0][i] = y_btm(xn_new[0][i]);
                    yn_new[grid.rows - 1][i] = y_top(xn_new[grid.rows - 1][i]);
                 }
            }
        }

        // --- Check Convergence ---
        double err_x = max_abs_diff(xn_new, grid.xn);
        double err_y = max_abs_diff(yn_new, grid.yn);

        // Update the grid for the next iteration
        grid.xn = xn_new;
        grid.yn = yn_new;

        // Print progress every 1000 iterations
        if ((iter + 1) % 1000 == 0) {
             std::cout << "Iter: " << iter + 1 << ", Max Err_x: " << err_x << ", Max Err_y: " << err_y << std::endl;
        }

        // Break the loop if tolerance is reached
        if (err_x < InputParams::tol && err_y < InputParams::tol) {
            std::cout << "Convergence reached after " << iter + 1 << " iterations." << std::endl;
            std::cout << "Final Max Err_x: " << err_x << ", Max Err_y: " << err_y << std::endl;
            break;
        }
    }

    if (iter == InputParams::max_iter) {
        std::cout << "Warning: Maximum iterations (" << InputParams::max_iter << ") reached without convergence." << std::endl;
         double err_x = max_abs_diff(xn_new, grid.xn); // Recalculate final error after last update
         double err_y = max_abs_diff(yn_new, grid.yn);
         std::cout << "Final Max Err_x: " << err_x << ", Max Err_y: " << err_y << std::endl;
    }

    // Final Boundary Node Adjustment
    std::vector<double> abs_dist_left(grid.cols);
    std::vector<double> abs_dist_rght(grid.cols);

    for (int i = 0; i < grid.cols; ++i) {
        double x_val = grid.xn[0][i]; // xn at j=0
        double y_val = grid.yn[0][i]; // yn at j=0
        
        double dist_from_origin = std::hypot(x_val, y_val);
        abs_dist_left[i] = std::abs(grid.fn_beg - x_val);
        abs_dist_rght[i] = std::abs(grid.fn_end - x_val);
    }

    // Find the index of the minimum absolute distance
    auto min_left_it = std::min_element(abs_dist_left.begin(), abs_dist_left.end());
    int min_dist_left_idx = std::distance(abs_dist_left.begin(), min_left_it);

    auto min_rght_it = std::min_element(abs_dist_rght.begin(), abs_dist_rght.end());
    int min_dist_rght_idx = std::distance(abs_dist_rght.begin(), min_rght_it);

    std::cout << "Adjusting boundary nodes at indices: left=" << min_dist_left_idx << ", right=" << min_dist_rght_idx << std::endl;

    // Adjust the four corner points corresponding to the function start/end
    // Ensure indices are within bounds
    if (min_dist_left_idx >= 0 && min_dist_left_idx < grid.cols) {
        grid.xn[grid.rows - 1][min_dist_left_idx] = grid.fn_beg; // Top-Left of function region
        grid.yn[grid.rows - 1][min_dist_left_idx] = y_top(grid.fn_beg); // Match function value
        grid.xn[0][min_dist_left_idx]               = grid.fn_beg; // Bottom-Left of function region
        grid.yn[0][min_dist_left_idx]               = y_btm(grid.fn_beg); // Match function value
    }
     if (min_dist_rght_idx >= 0 && min_dist_rght_idx < grid.cols) {
        grid.xn[grid.rows - 1][min_dist_rght_idx] = grid.fn_end; // Top-Right of function region
        grid.yn[grid.rows - 1][min_dist_rght_idx] = y_top(grid.fn_end); // Match function value
        grid.xn[0][min_dist_rght_idx]               = grid.fn_end; // Bottom-Right of function region
        grid.yn[0][min_dist_rght_idx]               = y_btm(grid.fn_end); // Match function value
    }

    // Save the elliptic grid
    if (InputParams::save_elp) {
         std::cout << "Saving elliptic grid to: " << InputParams::elp_path << std::endl;
        std::ofstream outFile(InputParams::elp_path);
        if (outFile.is_open()) {
            outFile << std::fixed << std::setprecision(10); // Set precision for output
            outFile << grid.cols << " " << grid.rows << std::endl; // Write dimensions (in_max, jn_max)

             // Write xn coordinates (row by row)
            for (int j = 0; j < grid.rows; ++j) {
                for (int i = 0; i < grid.cols; ++i) {
                    outFile << grid.xn[j][i] << (i == grid.cols - 1 ? "" : " ");
                }
                outFile << std::endl;
            }

            // Write yn coordinates (row by row)
             for (int j = 0; j < grid.rows; ++j) {
                for (int i = 0; i < grid.cols; ++i) {
                    outFile << grid.yn[j][i] << (i == grid.cols - 1 ? "" : " ");
                }
                outFile << std::endl;
            }
            outFile.close();
            std::cout << "Elliptic grid saved successfully." << std::endl;
        } else {
            std::cerr << "Error: Unable to open file for writing elliptic grid: " << InputParams::elp_path << std::endl;
        }
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> duration = end_time - start_time;
    std::cout << "Elliptic grid generation took " << duration.count() << " seconds." << std::endl;
}

// Euler Solver

// Grid Variables
struct GridVars {
    int in = 0, jn = 0, ic = 0, jc = 0; // Current indices
    int in_max = 0, jn_max = 0, ic_max = 0, jc_max = 0; // Max indices

    std::vector<std::vector<double>> xn, yn, area;
    std::vector<std::vector<double>> dt;
    double dt_min = 0.0; // Minimum time step
};

// Flow Variables
struct FlowVars {
    std::vector<std::vector<double>> dens, xvel, yvel, vmag, enrg, temp, vsnd, mach, pres, entr;
};

// Flux Variables
struct FluxVars {
    // State vector, fluxes, residual, dissipation
    std::vector<std::vector<std::vector<double>>> q, f, g;
    // Residual and dissipation are only needed for real cells (1..ic_max, 1..jc_max)
    std::vector<std::vector<std::vector<double>>> res, dis;
};

// Timing Variables
struct Timing {
    std::chrono::high_resolution_clock::time_point start_time, end_time;
    std::chrono::duration<double> elapsed_seconds;
};

// Declare global instances of the structs
GridVars grid;
FlowVars flow;
FluxVars flux;
Timing timing_data; // Use a specific instance for timing

struct IntPair { int i; int j; };
struct DoublePair { double x; double y; };

IntPair ijcell_to_ijnode(int ic, int jc, int node) {
    switch (node) {
        case 1: return {ic    , jc    }; // Southwest corner (a)
        case 2: return {ic + 1, jc    }; // Southeast corner (b)
        case 3: return {ic + 1, jc + 1}; // Northeast corner (c)
        case 4: return {ic    , jc + 1}; // Northwest corner (d)
        default:
            throw std::runtime_error("Invalid node index in ijcell_to_ijnode");
    }
}

double length(int ic, int jc, int dir) {
    IntPair node_a = ijcell_to_ijnode(ic, jc, 1); // SW
    IntPair node_b = ijcell_to_ijnode(ic, jc, 2); // SE
    IntPair node_c = ijcell_to_ijnode(ic, jc, 3); // NE
    IntPair node_d = ijcell_to_ijnode(ic, jc, 4); // NW

    int ia = node_a.i + 1; int ja = node_a.j + 1;
    int ib = node_b.i + 1; int jb = node_b.j + 1;
    int ic_node = node_c.i + 1; int jc_node = node_c.j + 1;
    int id = node_d.i + 1; int jd = node_d.j + 1;

    double dx = 0.0, dy = 0.0;

    switch (dir) {
        case 1: // North face (d -> c)
            dx = grid.xn[ic_node][jc_node] - grid.xn[id][jd];
            dy = grid.yn[ic_node][jc_node] - grid.yn[id][jd];
            break;
        case 2: // South face (a -> b)
            dx = grid.xn[ib][jb] - grid.xn[ia][ja];
            dy = grid.yn[ib][jb] - grid.yn[ia][ja];
            break;
        case 3: // East face (b -> c)
            dx = grid.xn[ic_node][jc_node] - grid.xn[ib][jb];
            dy = grid.yn[ic_node][jc_node] - grid.yn[ib][jb];
            break;
        case 4: // West face (a -> d)
            dx = grid.xn[id][jd] - grid.xn[ia][ja];
            dy = grid.yn[id][jd] - grid.yn[ia][ja];
            break;
        default:
            throw std::runtime_error("Invalid direction index in length");
    }
    return std::hypot(dx, dy);
}

DoublePair normal(int ic, int jc, int dir) {
    IntPair node_a = ijcell_to_ijnode(ic, jc, 1); // SW
    IntPair node_b = ijcell_to_ijnode(ic, jc, 2); // SE
    IntPair node_c = ijcell_to_ijnode(ic, jc, 3); // NE
    IntPair node_d = ijcell_to_ijnode(ic, jc, 4); // NW

    int ia = node_a.i + 1; int ja = node_a.j + 1;
    int ib = node_b.i + 1; int jb = node_b.j + 1;
    int ic_node = node_c.i + 1; int jc_node = node_c.j + 1;
    int id = node_d.i + 1; int jd = node_d.j + 1;

    double dx = 0.0, dy = 0.0;
    double face_length = length(ic, jc, dir);

    if (face_length == 0.0) {
         throw std::runtime_error("Zero length face encountered in normal calculation");
    }

    switch (dir) {
        case 1: // North face (d -> c)
            dx = grid.xn[ic_node][jc_node] - grid.xn[id][jd];
            dy = grid.yn[ic_node][jc_node] - grid.yn[id][jd];
            // Normal is (dy, -dx) normalized
            return {dy / face_length, -dx / face_length};
        case 2: // South face (a -> b)
            dx = grid.xn[ib][jb] - grid.xn[ia][ja];
            dy = grid.yn[ib][jb] - grid.yn[ia][ja];
             return {dy / face_length, -dx / face_length};
        case 3: // East face (b -> c)
            dx = grid.xn[ic_node][jc_node] - grid.xn[ib][jb];
            dy = grid.yn[ic_node][jc_node] - grid.yn[ib][jb];
            // Normal is (dy, -dx) normalized
            return {dy / face_length, -dx / face_length};
        case 4: // West face (a -> d)
            dx = grid.xn[id][jd] - grid.xn[ia][ja];
            dy = grid.yn[id][jd] - grid.yn[ia][ja];
             // Normal is (-dy, dx) normalized
             return {-dy / face_length, dx / face_length};
        default:
            throw std::runtime_error("Invalid direction index in normal");
    }
}

// Helper to get max absolute value of a specific component in res-dis
double max_abs_res_dis(int kf) {
    double max_val = 0.0;
    int k = kf - 1;
    for (int ic = 1; ic <= grid.ic_max; ++ic) {
        for (int jc = 1; jc <= grid.jc_max; ++jc) {
            double current_val = std::abs(flux.res[ic - 1][jc - 1][k] - flux.dis[ic - 1][jc - 1][k]);
            if (current_val > max_val) {
                max_val = current_val;
            }
        }
    }
    return max_val;
}

// Helper to get max absolute value of a specific component in a 3D vector
double max_abs_vec3d(const std::vector<std::vector<std::vector<double>>>& vec, int kf) {
     double max_val = 0.0;
     int k = kf - 1;
     for (size_t i = 0; i < vec.size(); ++i) { // ic_max dimension
         if (!vec[i].empty()) {
             for (size_t j = 0; j < vec[i].size(); ++j) { // jc_max dimension
                 if (vec[i][j].size() > k) {
                     double current_val = std::abs(vec[i][j][k]);
                     if (current_val > max_val) {
                         max_val = current_val;
                     }
                 }
             }
         }
     }
     return max_val;
}

// Helper to get overall max absolute value in a 3D vector
double max_abs_vec3d_overall(const std::vector<std::vector<std::vector<double>>>& vec) {
     double max_val = 0.0;
     // Assuming vec is dimensioned like res/dis: ic_max x jc_max x 4
     for (size_t i = 0; i < vec.size(); ++i) {
         if (!vec[i].empty()) {
             for (size_t j = 0; j < vec[i].size(); ++j) {
                 if (!vec[i][j].empty()) {
                     for(size_t k = 0; k < vec[i][j].size(); ++k) {
                         double current_val = std::abs(vec[i][j][k]);
                         if (current_val > max_val) {
                             max_val = current_val;
                         }
                     }
                 }
             }
         }
     }
     return max_val;
}

void startup() {
    timing_data.start_time = std::chrono::high_resolution_clock::now();
    std::cout << "Running startup..." << std::endl;

    std::ifstream grid_file(InputParams::elp_path);
    if (!grid_file) {
        throw std::runtime_error("Error opening grid file");
    }

    grid_file >> grid.in_max >> grid.jn_max;
    if (!grid_file) {
         throw std::runtime_error("Error reading grid dimensions from file.");
    }

    std::cout << grid.in_max << "x" << grid.jn_max << " grid" << std::endl;

    int xn_rows = grid.in_max + 4;
    int xn_cols = grid.jn_max + 4;
    grid.xn.resize(xn_rows, std::vector<double>(xn_cols));
    grid.yn.resize(xn_rows, std::vector<double>(xn_cols));

    // Read grid coordinates
    for (int jn = 1; jn <= grid.jn_max; ++jn) {
        for (int in = 1; in <= grid.in_max; ++in) {
            grid_file >> grid.xn[in + 1][jn + 1];
        }
    }
     for (int jn = 1; jn <= grid.jn_max; ++jn) {
        for (int in = 1; in <= grid.in_max; ++in) {
            grid_file >> grid.yn[in + 1][jn + 1];
        }
    }

    if (!grid_file) {
         // Check for errors after reading all expected data
         if (grid_file.eof()) {
              std::cerr << "Warning: Reached end of file prematurely while reading grid data." << std::endl;
         } else {
              throw std::runtime_error("Error reading grid coordinate data from file.");
         }
    }

    grid_file.close();

    timing_data.end_time = std::chrono::high_resolution_clock::now();
    timing_data.elapsed_seconds = timing_data.end_time - timing_data.start_time;
    std::cout << "Startup took " << timing_data.elapsed_seconds.count() << " seconds" << std::endl;
}

void allocation() {
    timing_data.start_time = std::chrono::high_resolution_clock::now();
    std::cout << "Running allocation..." << std::endl;

    // Define cell counts based on node counts
    grid.ic_max = grid.in_max - 1;
    grid.jc_max = grid.jn_max - 1;

    // Cell dimensions including ghost layers
    int cell_rows_ghost = grid.ic_max + 4;
    int cell_cols_ghost = grid.jc_max + 4;

    // Cell dimensions for real cells only
    int cell_rows_real = grid.ic_max;
    int cell_cols_real = grid.jc_max;

    // Allocate grid arrays
    grid.area.resize(cell_rows_ghost, std::vector<double>(cell_cols_ghost));
    grid.dt.resize(cell_rows_real, std::vector<double>(cell_cols_real)); // Real cells only

    // Allocate flux arrays (state vector, fluxes) - include ghost cells
    flux.q.resize(cell_rows_ghost, std::vector<std::vector<double>>(cell_cols_ghost, std::vector<double>(4)));
    flux.f.resize(cell_rows_ghost, std::vector<std::vector<double>>(cell_cols_ghost, std::vector<double>(4)));
    flux.g.resize(cell_rows_ghost, std::vector<std::vector<double>>(cell_cols_ghost, std::vector<double>(4)));

    // Allocate flux arrays (residual, dissipation) - real cells only
    flux.res.resize(cell_rows_real, std::vector<std::vector<double>>(cell_cols_real, std::vector<double>(4)));
    flux.dis.resize(cell_rows_real, std::vector<std::vector<double>>(cell_cols_real, std::vector<double>(4)));

    // Allocate flow property arrays - include ghost cells
    flow.dens.resize(cell_rows_ghost, std::vector<double>(cell_cols_ghost));
    flow.xvel.resize(cell_rows_ghost, std::vector<double>(cell_cols_ghost));
    flow.yvel.resize(cell_rows_ghost, std::vector<double>(cell_cols_ghost));
    flow.vmag.resize(cell_rows_ghost, std::vector<double>(cell_cols_ghost));
    flow.enrg.resize(cell_rows_ghost, std::vector<double>(cell_cols_ghost));
    flow.temp.resize(cell_rows_ghost, std::vector<double>(cell_cols_ghost));
    flow.vsnd.resize(cell_rows_ghost, std::vector<double>(cell_cols_ghost));
    flow.mach.resize(cell_rows_ghost, std::vector<double>(cell_cols_ghost));
    flow.pres.resize(cell_rows_ghost, std::vector<double>(cell_cols_ghost));
    flow.entr.resize(cell_rows_ghost, std::vector<double>(cell_cols_ghost));

    timing_data.end_time = std::chrono::high_resolution_clock::now();
    timing_data.elapsed_seconds = timing_data.end_time - timing_data.start_time;
    std::cout << "Allocation took " << timing_data.elapsed_seconds.count() << " seconds" << std::endl;
}

void ghost() {
    timing_data.start_time = std::chrono::high_resolution_clock::now();
    std::cout << "Running ghost..." << std::endl;

    double dx_inlet = (grid.in_max > 1) ? (grid.xn[2][2] - grid.xn[1][2]) : 1.0;
    dx_inlet = 5.0 / (grid.in_max - 1);

    // Front two columns
    for (int jn_f = 1; jn_f <= grid.jn_max; ++jn_f) {
        int j = jn_f + 1;
        for (int in_f = -1; in_f <= 0; ++in_f) {
            int i = in_f + 1;
             grid.xn[i][j] = (5.0 / (grid.in_max - 1)) * (in_f - 1);
             grid.yn[i][j] = grid.yn[1 + 1][j];
        }
    }

    // Back two columns
     double dx_outlet = (grid.in_max > 1) ? (grid.xn[grid.in_max+1][2] - grid.xn[grid.in_max][2]) : 1.0;
     dx_outlet = 5.0 / (grid.in_max - 1);

    for (int jn_f = 1; jn_f <= grid.jn_max; ++jn_f) {
         int j = jn_f + 1;
        for (int in_f = grid.in_max + 1; in_f <= grid.in_max + 2; ++in_f) {
            int i = in_f + 1;
             grid.xn[i][j] = grid.xn[grid.in_max + 1][j] + (5.0 / (grid.in_max - 1)) * (in_f - grid.in_max);
             grid.yn[i][j] = grid.yn[grid.in_max + 1][j];
             grid.yn[i][j] = grid.yn[1 + 1][j];
        }
    }

     // Top two rows
     double dy_top = (grid.jn_max > 1) ? (grid.yn[2][grid.jn_max+1] - grid.yn[2][grid.jn_max]) : 1.0;
     dy_top = (grid.yn[2][grid.jn_max+1] - grid.yn[2][1+1]) * (1.0 / (grid.jn_max - 1));

     for (int in_f = -1; in_f <= grid.in_max + 2; ++in_f) {
         int i = in_f + 1;
         double delta_y_wall = grid.yn[i][grid.jn_max + 1] - grid.yn[i][1 + 1];

         for (int jn_f = grid.jn_max + 1; jn_f <= grid.jn_max + 2; ++jn_f) {
             int j = jn_f + 1;
             grid.xn[i][j] = grid.xn[i][1 + 1];
             grid.yn[i][j] = grid.yn[i][grid.jn_max + 1] + delta_y_wall * (1.0 / (grid.jn_max - 1)) * (jn_f - grid.jn_max);
         }
     }

     // Bottom two rows
     double dy_bottom = (grid.jn_max > 1) ? (grid.yn[2][2] - grid.yn[2][1]) : 1.0;
     dy_bottom = (grid.yn[2][grid.jn_max+1] - grid.yn[2][1+1]) * (1.0 / (grid.jn_max - 1));

     for (int in_f = -1; in_f <= grid.in_max + 2; ++in_f) {
         int i = in_f + 1;
         double delta_y_wall = grid.yn[i][grid.jn_max + 1] - grid.yn[i][1 + 1];

         for (int jn_f = -1; jn_f <= 0; ++jn_f) {
             int j = jn_f + 1;
             grid.xn[i][j] = grid.xn[i][1 + 1];
             grid.yn[i][j] = grid.yn[i][1 + 1] + delta_y_wall * (1.0 / (grid.jn_max - 1)) * (jn_f - 1);
         }
     }

    timing_data.end_time = std::chrono::high_resolution_clock::now();
    timing_data.elapsed_seconds = timing_data.end_time - timing_data.start_time;
    std::cout << "Ghost took " << timing_data.elapsed_seconds.count() << " seconds" << std::endl;
}

void get_area() {
    timing_data.start_time = std::chrono::high_resolution_clock::now();
    std::cout << "Running get_area..." << std::endl;

    // Loop over all cells, including ghost cells
    for (int ic_f = -1; ic_f <= grid.ic_max + 2; ++ic_f) {
        for (int jc_f = -1; jc_f <= grid.jc_max + 2; ++jc_f) {
            // Convert cell indices to node indices
            IntPair node_a = ijcell_to_ijnode(ic_f, jc_f, 1); // SW
            IntPair node_b = ijcell_to_ijnode(ic_f, jc_f, 2); // SE
            IntPair node_c = ijcell_to_ijnode(ic_f, jc_f, 3); // NE
            IntPair node_d = ijcell_to_ijnode(ic_f, jc_f, 4); // NW

            int ia = node_a.i + 1; int ja = node_a.j + 1;
            int ib = node_b.i + 1; int jb = node_b.j + 1;
            int ic_node = node_c.i + 1; int jc_node = node_c.j + 1;
            int id = node_d.i + 1; int jd = node_d.j + 1;

            double term1 = (grid.xn[ic_node][jc_node] - grid.xn[ia][ja]) * (grid.yn[id][jd] - grid.yn[ib][jb]);
            double term2 = (grid.xn[id][jd] - grid.xn[ib][jb]) * (grid.yn[ic_node][jc_node] - grid.yn[ia][ja]);

            grid.area[ic_f + 1][jc_f + 1] = 0.5 * (term1 - term2);
        }
    }

    double l_ref_sq = l_ref * l_ref;
    if (l_ref_sq != 1.0) {
         for (int i = 0; i < grid.ic_max + 4; ++i) {
             for (int j = 0; j < grid.jc_max + 4; ++j) {
                 grid.area[i][j] /= l_ref_sq;
             }
         }
    }


    timing_data.end_time = std::chrono::high_resolution_clock::now();
    timing_data.elapsed_seconds = timing_data.end_time - timing_data.start_time;
    std::cout << "Get Area took " << timing_data.elapsed_seconds.count() << " seconds" << std::endl;
}

void initializer() {
    timing_data.start_time = std::chrono::high_resolution_clock::now();
    std::cout << "Running initializer..." << std::endl;

    double inlet_height = grid.yn[1 + 1][grid.jc_max + 1] - grid.yn[1 + 1][1 + 1];

    // Loop over all cells, including ghost cells
    for (int ic_f = -1; ic_f <= grid.ic_max + 2; ++ic_f) {
        double height1 = grid.yn[ic_f + 1][grid.jc_max + 1] - grid.yn[ic_f + 1][1 + 1];
        double height2 = grid.yn[ic_f + 2][grid.jc_max + 1] - grid.yn[ic_f + 2][1 + 1];
        double current_avg_domain_height = 0.5 * (height1 + height2);

        // Avoid division by zero if height is zero
        double mach_continuity = InputParams::mach_inf;
        if (current_avg_domain_height != 0.0) {
             mach_continuity = InputParams::mach_inf * inlet_height / current_avg_domain_height;
        } else if (inlet_height == 0.0) {
             mach_continuity = InputParams::mach_inf;
        } else {
             std::cerr << "Warning: Zero domain height encountered at ic=" << ic_f << " during initialization." << std::endl;
             mach_continuity = InputParams::mach_inf;
        }

        for (int jc_f = -1; jc_f <= grid.jc_max + 2; ++jc_f) {
            int i = ic_f + 1;
            int j = jc_f + 1;

            // Get node indices for cell
            IntPair node_a = ijcell_to_ijnode(ic_f, jc_f, 1); // SW
            IntPair node_b = ijcell_to_ijnode(ic_f, jc_f, 2); // SE
            IntPair node_c = ijcell_to_ijnode(ic_f, jc_f, 3); // NE
            IntPair node_d = ijcell_to_ijnode(ic_f, jc_f, 4); // NW

            int ia = node_a.i + 1; int ja = node_a.j + 1;
            int ib = node_b.i + 1; int jb = node_b.j + 1;
            int ic_node = node_c.i + 1; int jc_node = node_c.j + 1;
            int id = node_d.i + 1; int jd = node_d.j + 1;

            // Calculate cell angle of attack
            double dx_top = grid.xn[id][jd] - grid.xn[ic_node][jc_node]; // d -> c
            double dy_top = grid.yn[id][jd] - grid.yn[ic_node][jc_node];
            double dx_bottom = grid.xn[ib][jb] - grid.xn[ia][ja]; // a -> b
            double dy_bottom = grid.yn[ib][jb] - grid.yn[ia][ja];

            double slope_top = (dx_top != 0.0) ? dy_top / dx_top : 0.0; // Handle vertical face
            double slope_bottom = (dx_bottom != 0.0) ? dy_bottom / dx_bottom : 0.0; // Handle vertical face

            double cell_aoa = std::atan(0.5 * (slope_top + slope_bottom));

            // Initialize state vector q
            flux.q[i][j][0] = 1.0; // rho
            flux.q[i][j][1] = mach_continuity * std::cos(cell_aoa); // rho*u
            flux.q[i][j][2] = mach_continuity * std::sin(cell_aoa); // rho*v
            flux.q[i][j][3] = over_gtgm1 + 0.5 * mach_continuity * mach_continuity; // rho*E

            // Initialize flow properties
            flow.dens[i][j] = flux.q[i][j][0];
            flow.xvel[i][j] = flux.q[i][j][1] / flow.dens[i][j];
            flow.yvel[i][j] = flux.q[i][j][2] / flow.dens[i][j];
            flow.enrg[i][j] = flux.q[i][j][3] / flow.dens[i][j];

            flow.vmag[i][j] = std::hypot(flow.xvel[i][j], flow.yvel[i][j]);
            double enrg_dim = flow.enrg[i][j] * a_ref * a_ref;
            double vmag_dim_sq = flow.vmag[i][j] * a_ref * flow.vmag[i][j] * a_ref;
            double temp_dim = (enrg_dim - 0.5 * vmag_dim_sq) / cv_ref;

            flow.temp[i][j] = temp_dim / T_ref;
            flow.vsnd[i][j] = std::sqrt(gamma * R_ref * temp_dim) / a_ref;
            if (flow.vsnd[i][j] == 0.0) {
                 flow.mach[i][j] = 0.0;
            } else {
                 flow.mach[i][j] = flow.vmag[i][j] / flow.vsnd[i][j];
            }
            flow.pres[i][j] = gamm1 * flow.dens[i][j] * (flow.enrg[i][j] - 0.5 * flow.vmag[i][j] * flow.vmag[i][j]);
            if (flow.dens[i][j] <= 0.0) {
                 flow.entr[i][j] = 0.0;
                 std::cerr << "Warning: Non-positive density encountered at (" << ic_f << "," << jc_f << ") during initialization." << std::endl;
            } else {
                 flow.entr[i][j] = flow.pres[i][j] / std::pow(flow.dens[i][j], gamma);
            }


            // Initialize fluxes f and g
            double rho = flow.dens[i][j];
            double u = flow.xvel[i][j];
            double v = flow.yvel[i][j];
            double p = flow.pres[i][j];
            double rhoE = flux.q[i][j][3];

            flux.f[i][j][0] = rho * u;         // rho*u
            flux.f[i][j][1] = rho * u * u + p; // rho*u^2 + p
            flux.f[i][j][2] = rho * u * v;     // rho*u*v
            flux.f[i][j][3] = (rhoE + p) * u;  // (rho*E + p) * u

            flux.g[i][j][0] = rho * v;         // rho*v
            flux.g[i][j][1] = rho * v * u;     // rho*v*u
            flux.g[i][j][2] = rho * v * v + p; // rho*v^2 + p
            flux.g[i][j][3] = (rhoE + p) * v;  // (rho*E + p) * v
        }
    }

    timing_data.end_time = std::chrono::high_resolution_clock::now();
    timing_data.elapsed_seconds = timing_data.end_time - timing_data.start_time;
    std::cout << "Initializer took " << timing_data.elapsed_seconds.count() << " seconds" << std::endl;
}

void timestep() {
    timing_data.start_time = std::chrono::high_resolution_clock::now();
    std::cout << "Running timestep..." << std::endl;

    double min_dt_val = std::numeric_limits<double>::max();

    // Loop over real cells only
    for (int ic_f = 1; ic_f <= grid.ic_max; ++ic_f) {
        for (int jc_f = 1; jc_f <= grid.jc_max; ++jc_f) {
            int i = ic_f + 1;
            int j = jc_f + 1;

            // Get normal vectors for the four faces of cell (ic_f, jc_f)
            DoublePair nn = normal(ic_f, jc_f, 1); // North
            DoublePair ns = normal(ic_f, jc_f, 2); // South
            DoublePair ne = normal(ic_f, jc_f, 3); // East
            DoublePair nw = normal(ic_f, jc_f, 4); // West

            // Get flow properties at cell center (i, j)
            double u = flow.xvel[i][j];
            double v = flow.yvel[i][j];
            double a = flow.vsnd[i][j]; // speed of sound

            // Calculate eigenvalues (spectral radius) for each face
            double eign = std::abs(u * nn.x + v * nn.y) + a;
            double eigs = std::abs(u * ns.x + v * ns.y) + a;
            double eige = std::abs(u * ne.x + v * ne.y) + a;
            double eigw = std::abs(u * nw.x + v * nw.y) + a;

            // Get face lengths
            double len_n = length(ic_f, jc_f, 1);
            double len_s = length(ic_f, jc_f, 2);
            double len_e = length(ic_f, jc_f, 3);
            double len_w = length(ic_f, jc_f, 4);

            // Calculate denominator for dt calculation
            double denominator = eign * len_n + eigs * len_s + eige * len_e + eigw * len_w;

            // Calculate dt for this cell
            double current_dt = 0.0;
            if (denominator != 0.0) {
                current_dt = (2.0 * grid.area[i][j]) / denominator;
            } else {
                current_dt = std::numeric_limits<double>::max();
                std::cerr << "Warning: Zero denominator encountered in timestep calculation at (" << ic_f << "," << jc_f << ")." << std::endl;
            }


            // Store dt in the dt array
            grid.dt[ic_f - 1][jc_f - 1] = current_dt;

            // Update minimum dt found so far
            if (current_dt < min_dt_val) {
                min_dt_val = current_dt;
            }
        }
    }

    // Apply CFL number to get the final minimum time step for the simulation
    grid.dt_min = cfl * min_dt_val;

     if (grid.dt_min <= 0.0) {
         throw std::runtime_error("Calculated dt_min is non-positive. Check grid or flow state.");
     }

    timing_data.end_time = std::chrono::high_resolution_clock::now();
    timing_data.elapsed_seconds = timing_data.end_time - timing_data.start_time;
    std::cout << "Timestep took " << timing_data.elapsed_seconds.count() << " seconds" << std::endl;
     std::cout << "Minimum time step (dt_min * CFL): " << grid.dt_min << std::endl;
}

void bcinout() {
    // Freestream stagnation conditions
    double temp_inf = 1.0;
    double stag_temp_inf = temp_inf * (1.0 + 0.5 * gamm1 * InputParams::mach_inf * InputParams::mach_inf);
    double stag_pres_inf = p_inf * std::pow(1.0 + 0.5 * gamm1 * InputParams::mach_inf * InputParams::mach_inf, gamma_over_gamm1);

    // Inlet BCs
    double riem1_inf = InputParams::mach_inf + 2.0 * over_gamm1;
    double riem1_1 = riem1_inf;

    // Loop over j boundary, including ghost cells
    for (int jc_f = -1; jc_f <= grid.jc_max + 2; ++jc_f) {
        int j = jc_f + 1;
        int i_interior = 3;

        // Get Riem2 from interior cell
        double vmag_2 = flow.vmag[i_interior][j];
        double vsnd_2 = flow.vsnd[i_interior][j];
        double riem2_2 = vmag_2 - 2.0 * vsnd_2 * over_gamm1;
        double riem2_1 = riem2_2;

        // Calculate properties at inlet boundary
        int i_boundary = 2;

        // 3. Find velocity magnitude at i=1
        flow.vmag[i_boundary][j] = 0.5 * (riem1_1 + riem2_1);

        // 4. Find u and v at i=1
        flow.xvel[i_boundary][j] = flow.vmag[i_boundary][j] * std::cos(inlet_aoa);
        flow.yvel[i_boundary][j] = flow.vmag[i_boundary][j] * std::sin(inlet_aoa);

        // 5. Find speed of sound at i=1
        flow.vsnd[i_boundary][j] = 0.25 * gamm1 * (riem1_1 - riem2_1);
        if (flow.vsnd[i_boundary][j] <= 0) { // Physical constraint
             std::cerr << "Warning: Non-positive speed of sound calculated at inlet (" << i_boundary << "," << jc_f << "). Clamping." << std::endl;
             flow.vsnd[i_boundary][j] = 1e-6;
        }

        // 6. Find mach number at i=1
        flow.mach[i_boundary][j] = flow.vmag[i_boundary][j] / flow.vsnd[i_boundary][j];

        // 7. Find static pressure at i=1
        double pres_denom = 1.0 + 0.5 * gamm1 * flow.mach[i_boundary][j] * flow.mach[i_boundary][j];
        if (pres_denom <= 0) {
             std::cerr << "Warning: Non-positive denominator for pressure calculation at inlet (" << i_boundary << "," << jc_f << ")." << std::endl;
             flow.pres[i_boundary][j] = flow.pres[i_interior][j];
        } else {
             flow.pres[i_boundary][j] = stag_pres_inf / std::pow(pres_denom, gamma_over_gamm1);
        }

        // 8. Find density at i=1
        double vsnd_sq = flow.vsnd[i_boundary][j] * flow.vsnd[i_boundary][j];
        if (vsnd_sq == 0) {
             std::cerr << "Warning: Zero speed of sound squared at inlet (" << i_boundary << "," << jc_f << "). Extrapolating density." << std::endl;
             flow.dens[i_boundary][j] = flow.dens[i_interior][j];
        } else {
             flow.dens[i_boundary][j] = (gamma * flow.pres[i_boundary][j]) / vsnd_sq;
        }
         if (flow.dens[i_boundary][j] <= 0) {
             std::cerr << "Warning: Non-positive density calculated at inlet (" << i_boundary << "," << jc_f << "). Extrapolating." << std::endl;
             flow.dens[i_boundary][j] = flow.dens[i_interior][j];
             if(flow.dens[i_boundary][j] <= 0) flow.dens[i_boundary][j] = 1.0;
         }

        // 9. Find energy at i=1
        flow.enrg[i_boundary][j] = flow.pres[i_boundary][j] / (flow.dens[i_boundary][j] * gamm1) + 0.5 * flow.vmag[i_boundary][j] * flow.vmag[i_boundary][j];

        // 10. Find T and s
        double temp_denom = 1.0 + 0.5 * gamm1 * flow.mach[i_boundary][j] * flow.mach[i_boundary][j];
         if (temp_denom <= 0) {
             std::cerr << "Warning: Non-positive denominator for temperature calculation at inlet (" << i_boundary << "," << jc_f << ")." << std::endl;
             flow.temp[i_boundary][j] = flow.temp[i_interior][j];
         } else {
             flow.temp[i_boundary][j] = stag_temp_inf / temp_denom;
         }
         
         if (flow.dens[i_boundary][j] <= 0.0) {
             std::cerr << "Warning: Non-positive density for entropy calculation at inlet (" << i_boundary << "," << jc_f << ")." << std::endl;
             flow.entr[i_boundary][j] = flow.entr[i_interior][j];
         } else {
             flow.entr[i_boundary][j] = flow.pres[i_boundary][j] / std::pow(flow.dens[i_boundary][j], gamma);
         }


        // 11. Update state vector q at i=1
        flux.q[i_boundary][j][0] = flow.dens[i_boundary][j];
        flux.q[i_boundary][j][1] = flow.dens[i_boundary][j] * flow.xvel[i_boundary][j];
        flux.q[i_boundary][j][2] = flow.dens[i_boundary][j] * flow.yvel[i_boundary][j];
        flux.q[i_boundary][j][3] = flow.dens[i_boundary][j] * flow.enrg[i_boundary][j];

        for (int k = 0; k < 4; ++k) {
             flux.q[1][j][k] = flux.q[i_boundary][j][k];
             flux.q[0][j][k] = flux.q[1][j][k];
        }
    }


    // Outlet BCs

    // Loop over j boundary, including ghost cells
    for (int jc_f = -1; jc_f <= grid.jc_max + 2; ++jc_f) {
        int j = jc_f + 1;
        int i_interior = grid.ic_max;

        int i_boundary = grid.ic_max + 1;

        // 1. Static pressure at i = ic_max
        if (flow.mach[i_interior][j] >= 1.0) {
            // Supersonic case: extrapolate pressure from interior
            flow.pres[i_boundary][j] = flow.pres[i_interior][j];
        } else {
            // Subsonic case: set fixed exit pressure
            flow.pres[i_boundary][j] = p_exit;
        }
         if (flow.pres[i_boundary][j] <= 0) {
             std::cerr << "Warning: Non-positive pressure calculated at outlet (" << i_boundary << "," << jc_f << "). Extrapolating." << std::endl;
             flow.pres[i_boundary][j] = flow.pres[i_interior][j];
             if(flow.pres[i_boundary][j] <= 0) flow.pres[i_boundary][j] = p_inf;
         }

        // 2. Entropy at i = ic_max
        flow.entr[i_boundary][j] = flow.entr[i_interior][j];

        // 3. Riem1 from interior cell (ic=ic_max-1)
        double vmag_im1 = flow.vmag[i_interior][j];
        double vsnd_im1 = flow.vsnd[i_interior][j];
        double riem1_im1 = vmag_im1 + 2.0 * vsnd_im1 * over_gamm1;

        // 4. y-velocity at i = ic_max
        flow.yvel[i_boundary][j] = flow.yvel[i_interior][j];

        // 5. Calculate other variables at i = ic_max
        if (flow.entr[i_boundary][j] <= 0) {
             std::cerr << "Warning: Non-positive entropy at outlet (" << i_boundary << "," << jc_f << "). Extrapolating density." << std::endl;
             flow.dens[i_boundary][j] = flow.dens[i_interior][j];
        } else {
             flow.dens[i_boundary][j] = std::pow(flow.pres[i_boundary][j] / flow.entr[i_boundary][j], over_gamma);
        }
         if (flow.dens[i_boundary][j] <= 0) {
             std::cerr << "Warning: Non-positive density calculated at outlet (" << i_boundary << "," << jc_f << "). Extrapolating." << std::endl;
             flow.dens[i_boundary][j] = flow.dens[i_interior][j];
              if(flow.dens[i_boundary][j] <= 0) flow.dens[i_boundary][j] = 1.0;
         }

        // Speed of sound from p, rho
        flow.vsnd[i_boundary][j] = std::sqrt((gamma * flow.pres[i_boundary][j]) / flow.dens[i_boundary][j]);
         if (flow.vsnd[i_boundary][j] <= 0) {
             std::cerr << "Warning: Non-positive speed of sound calculated at outlet (" << i_boundary << "," << jc_f << "). Clamping." << std::endl;
             flow.vsnd[i_boundary][j] = 1e-6;
         }

        // Velocity magnitude from Riem1
        flow.vmag[i_boundary][j] = riem1_im1 - 2.0 * flow.vsnd[i_boundary][j] * over_gamm1;
         if (flow.vmag[i_boundary][j] < 0) {
             std::cerr << "Warning: Negative velocity magnitude calculated at outlet (" << i_boundary << "," << jc_f << "). Clamping." << std::endl;
             flow.vmag[i_boundary][j] = 0.0;
         }

        // x-velocity from vmag and v
        double vmag_sq = flow.vmag[i_boundary][j] * flow.vmag[i_boundary][j];
        double vy_sq = flow.yvel[i_boundary][j] * flow.yvel[i_boundary][j];
        if (vmag_sq < vy_sq) {
            std::cerr << "Warning: vmag^2 < vy^2 at outlet (" << i_boundary << "," << jc_f << "). Setting vx=0." << std::endl;
            flow.xvel[i_boundary][j] = 0.0;
            flow.vmag[i_boundary][j] = std::abs(flow.yvel[i_boundary][j]);
        } else {
            flow.xvel[i_boundary][j] = std::sqrt(vmag_sq - vy_sq);
        }

        // Energy from p, rho, vmag
        flow.enrg[i_boundary][j] = flow.pres[i_boundary][j] / (flow.dens[i_boundary][j] * gamm1) + 0.5 * flow.vmag[i_boundary][j] * flow.vmag[i_boundary][j];

        // Temperature
        double enrg_dim = flow.enrg[i_boundary][j] * a_ref * a_ref;
        double vmag_dim_sq = flow.vmag[i_boundary][j] * a_ref * flow.vmag[i_boundary][j] * a_ref;
        double temp_dim = (enrg_dim - 0.5 * vmag_dim_sq) / cv_ref;
        flow.temp[i_boundary][j] = temp_dim / T_ref;

        // Mach number
        flow.mach[i_boundary][j] = flow.vmag[i_boundary][j] / flow.vsnd[i_boundary][j];

        // 6. Update state vector q at i = ic_max
        flux.q[i_boundary][j][0] = flow.dens[i_boundary][j];
        flux.q[i_boundary][j][1] = flow.dens[i_boundary][j] * flow.xvel[i_boundary][j];
        flux.q[i_boundary][j][2] = flow.dens[i_boundary][j] * flow.yvel[i_boundary][j];
        flux.q[i_boundary][j][3] = flow.dens[i_boundary][j] * flow.enrg[i_boundary][j];


        // Outlet Ghost Cells
        // Use zero-gradient extrapolation from ic=ic_max and ic=ic_max-1

        int i_ghost1 = grid.ic_max + 2;
        int i_ghost2 = grid.ic_max + 3;

        // Extrapolate q for k=1,2,3 (rho, rho*u, rho*v)
        for (int k = 0; k < 3; ++k) {
            flux.q[i_ghost1][j][k] = 2.0 * flux.q[i_boundary][j][k] - flux.q[i_interior][j][k];
             flux.q[i_ghost2][j][k] = 2.0 * flux.q[i_ghost1][j][k] - flux.q[i_boundary][j][k];
        }

        // Extrapolate energy (k=4) using fixed pressure p(ic_max)
        double rho_g1 = flux.q[i_ghost1][j][0];
        double rhou_g1 = flux.q[i_ghost1][j][1];
        double rhov_g1 = flux.q[i_ghost1][j][2];
        double vmag_sq_g1 = 0.0;
        if (rho_g1 > 1e-10) {
             vmag_sq_g1 = (rhou_g1 * rhou_g1 + rhov_g1 * rhov_g1) / (rho_g1 * rho_g1);
        } else {
             std::cerr << "Warning: Near-zero density in outlet ghost cell 1 (" << grid.ic_max + 1 << "," << jc_f << ")." << std::endl;
        }

        flux.q[i_ghost1][j][3] = flow.pres[i_boundary][j] * over_gamm1 + 0.5 * rho_g1 * vmag_sq_g1;

        // Second ghost layer (ic_max+2)
        double rho_g2 = flux.q[i_ghost2][j][0];
        double rhou_g2 = flux.q[i_ghost2][j][1];
        double rhov_g2 = flux.q[i_ghost2][j][2];
        double vmag_sq_g2 = 0.0;
         if (rho_g2 > 1e-10) {
             vmag_sq_g2 = (rhou_g2 * rhou_g2 + rhov_g2 * rhov_g2) / (rho_g2 * rho_g2);
        } else {
             std::cerr << "Warning: Near-zero density in outlet ghost cell 2 (" << grid.ic_max + 2 << "," << jc_f << ")." << std::endl;
        }
        flux.q[i_ghost2][j][3] = flow.pres[i_boundary][j] * over_gamm1 + 0.5 * rho_g2 * vmag_sq_g2;

    }
}

void bcwall() {
    // Loop over columns, including ghost columns
    for (int ic_f = -1; ic_f <= grid.ic_max + 2; ++ic_f) {
        int i = ic_f + 1;

        // Bottom Wall

        // Properties based on interior cell jc=1
        int j_interior_bottom = 1 + 1; // jc=1 -> j=2
        int j_ghost1_bottom = 0 + 1;   // jc=0 -> j=1
        int j_ghost2_bottom = -1 + 1;  // jc=-1 -> j=0

        // Normal vector of the top face of the jc=0 ghost cell (points upward)
        DoublePair norm_n = normal(ic_f, 0, 1); // Face 1 (North) of cell (ic_f, 0)

        // Velocity components from the interior cell (jc=1)
        double rho_int_b = flux.q[i][j_interior_bottom][0];
        double rhou_int_b = flux.q[i][j_interior_bottom][1];
        double rhov_int_b = flux.q[i][j_interior_bottom][2];
        double u_int_b = (rho_int_b != 0) ? rhou_int_b / rho_int_b : 0.0;
        double v_int_b = (rho_int_b != 0) ? rhov_int_b / rho_int_b : 0.0;

        // Dot product of interior velocity with normal vector
        double dot_n = u_int_b * norm_n.x + v_int_b * norm_n.y;
        dot_n = u_int_b * norm_n.x + v_int_b * norm_n.y;

        // First ghost layer
        flux.q[i][j_ghost1_bottom][0] = rho_int_b; // rho = rho_interior
        flux.q[i][j_ghost1_bottom][1] = rhou_int_b - 2.0 * rho_int_b * dot_n * norm_n.x;
        flux.q[i][j_ghost1_bottom][2] = rhov_int_b - 2.0 * rho_int_b * dot_n * norm_n.y;
        flux.q[i][j_ghost1_bottom][3] = flux.q[i][j_interior_bottom][3]; // rhoE = rhoE_interior

        // Update tracked quantities for jc=0 ghost cell
        flow.dens[i][j_ghost1_bottom] = flux.q[i][j_ghost1_bottom][0];
        if (flow.dens[i][j_ghost1_bottom] > 1e-10) {
            flow.xvel[i][j_ghost1_bottom] = flux.q[i][j_ghost1_bottom][1] / flow.dens[i][j_ghost1_bottom];
            flow.yvel[i][j_ghost1_bottom] = flux.q[i][j_ghost1_bottom][2] / flow.dens[i][j_ghost1_bottom];
            flow.enrg[i][j_ghost1_bottom] = flux.q[i][j_ghost1_bottom][3] / flow.dens[i][j_ghost1_bottom];
        } else {flow.xvel[i][j_ghost1_bottom]=0; flow.yvel[i][j_ghost1_bottom]=0; flow.enrg[i][j_ghost1_bottom]=0;}

        flow.vmag[i][j_ghost1_bottom] = std::hypot(flow.xvel[i][j_ghost1_bottom], flow.yvel[i][j_ghost1_bottom]);
        flow.pres[i][j_ghost1_bottom] = gamm1 * flow.dens[i][j_ghost1_bottom] * (flow.enrg[i][j_ghost1_bottom] - 0.5 * flow.vmag[i][j_ghost1_bottom] * flow.vmag[i][j_ghost1_bottom]);
         if (flow.pres[i][j_ghost1_bottom] <= 0) flow.pres[i][j_ghost1_bottom] = flow.pres[i][j_interior_bottom];

        double enrg_dim_g1b = flow.enrg[i][j_ghost1_bottom] * a_ref * a_ref;
        double vmag_dim_sq_g1b = flow.vmag[i][j_ghost1_bottom] * a_ref * flow.vmag[i][j_ghost1_bottom] * a_ref;
        double temp_dim_g1b = (enrg_dim_g1b - 0.5 * vmag_dim_sq_g1b) / cv_ref;
        flow.temp[i][j_ghost1_bottom] = temp_dim_g1b / T_ref;
        flow.vsnd[i][j_ghost1_bottom] = std::sqrt(gamma * R_ref * std::max(0.0, temp_dim_g1b)) / a_ref;
        if (flow.vsnd[i][j_ghost1_bottom] > 1e-10)
             flow.mach[i][j_ghost1_bottom] = flow.vmag[i][j_ghost1_bottom] / flow.vsnd[i][j_ghost1_bottom];
        else flow.mach[i][j_ghost1_bottom] = 0.0;
        if (flow.dens[i][j_ghost1_bottom] > 1e-10)
             flow.entr[i][j_ghost1_bottom] = flow.pres[i][j_ghost1_bottom] / std::pow(flow.dens[i][j_ghost1_bottom], gamma);
        else flow.entr[i][j_ghost1_bottom] = flow.entr[i][j_interior_bottom];


        // Second ghost layer
        int j_interior2_bottom = 3;
        double rho_int2_b = flux.q[i][j_interior2_bottom][0];
        double rhou_int2_b = flux.q[i][j_interior2_bottom][1];
        double rhov_int2_b = flux.q[i][j_interior2_bottom][2];

        flux.q[i][j_ghost2_bottom][0] = rho_int2_b;
        flux.q[i][j_ghost2_bottom][1] = rhou_int2_b - 2.0 * rho_int2_b * dot_n * norm_n.x;
        double u_int2_b = (rho_int2_b != 0) ? rhou_int2_b / rho_int2_b : 0.0;
        double v_int2_b = (rho_int2_b != 0) ? rhov_int2_b / rho_int2_b : 0.0;
        double dot_n2 = u_int2_b * norm_n.x + v_int2_b * norm_n.y;
        flux.q[i][j_ghost2_bottom][1] = rhou_int2_b - 2.0 * rho_int2_b * dot_n2 * norm_n.x;
        flux.q[i][j_ghost2_bottom][2] = rhov_int2_b - 2.0 * rho_int2_b * dot_n2 * norm_n.y;
        flux.q[i][j_ghost2_bottom][3] = flux.q[i][j_interior2_bottom][3];

        // Update tracked quantities for jc=-1 ghost cell
        flow.dens[i][j_ghost2_bottom] = flux.q[i][j_ghost2_bottom][0];
         if (flow.dens[i][j_ghost2_bottom] > 1e-10) {
             flow.xvel[i][j_ghost2_bottom] = flux.q[i][j_ghost2_bottom][1] / flow.dens[i][j_ghost2_bottom];
             flow.yvel[i][j_ghost2_bottom] = flux.q[i][j_ghost2_bottom][2] / flow.dens[i][j_ghost2_bottom];
             flow.enrg[i][j_ghost2_bottom] = flux.q[i][j_ghost2_bottom][3] / flow.dens[i][j_ghost2_bottom];
         } else {flow.xvel[i][j_ghost2_bottom]=0; flow.yvel[i][j_ghost2_bottom]=0; flow.enrg[i][j_ghost2_bottom]=0;}
         flow.vmag[i][j_ghost2_bottom] = std::hypot(flow.xvel[i][j_ghost2_bottom], flow.yvel[i][j_ghost2_bottom]);
         flow.pres[i][j_ghost2_bottom] = gamm1 * flow.dens[i][j_ghost2_bottom] * (flow.enrg[i][j_ghost2_bottom] - 0.5 * flow.vmag[i][j_ghost2_bottom] * flow.vmag[i][j_ghost2_bottom]);
         if (flow.pres[i][j_ghost2_bottom] <= 0) flow.pres[i][j_ghost2_bottom] = flow.pres[i][j_interior2_bottom];

         double enrg_dim_g2b = flow.enrg[i][j_ghost2_bottom] * a_ref * a_ref;
         double vmag_dim_sq_g2b = flow.vmag[i][j_ghost2_bottom] * a_ref * flow.vmag[i][j_ghost2_bottom] * a_ref;
         double temp_dim_g2b = (enrg_dim_g2b - 0.5 * vmag_dim_sq_g2b) / cv_ref;
         flow.temp[i][j_ghost2_bottom] = temp_dim_g2b / T_ref;
         flow.vsnd[i][j_ghost2_bottom] = std::sqrt(gamma * R_ref * std::max(0.0, temp_dim_g2b)) / a_ref;
         if (flow.vsnd[i][j_ghost2_bottom] > 1e-10)
             flow.mach[i][j_ghost2_bottom] = flow.vmag[i][j_ghost2_bottom] / flow.vsnd[i][j_ghost2_bottom];
         else flow.mach[i][j_ghost2_bottom] = 0.0;
         if (flow.dens[i][j_ghost2_bottom] > 1e-10)
             flow.entr[i][j_ghost2_bottom] = flow.pres[i][j_ghost2_bottom] / std::pow(flow.dens[i][j_ghost2_bottom], gamma);
         else flow.entr[i][j_ghost2_bottom] = flow.entr[i][j_interior2_bottom];


        // Top Wall

        // Properties based on interior cell jc=jc_max
        int j_interior_top = grid.jc_max + 1;
        int j_ghost1_top = grid.jc_max + 2;
        int j_ghost2_top = grid.jc_max + 3;

        // Normal vector of the bottom face of the jc=jc_max+1 ghost cell (points downward)
        DoublePair norm_s = normal(ic_f, grid.jc_max + 1, 2); // Face 2 (South) of cell (ic_f, jc_max+1)

        // Velocity components from the interior cell (jc=jc_max)
        double rho_int_t = flux.q[i][j_interior_top][0];
        double rhou_int_t = flux.q[i][j_interior_top][1];
        double rhov_int_t = flux.q[i][j_interior_top][2];
        double u_int_t = (rho_int_t != 0) ? rhou_int_t / rho_int_t : 0.0;
        double v_int_t = (rho_int_t != 0) ? rhov_int_t / rho_int_t : 0.0;

        // Dot product of interior velocity (jc=jc_max) with normal vector
        double dot_s = u_int_t * norm_s.x + v_int_t * norm_s.y;

        // First ghost layer
        flux.q[i][j_ghost1_top][0] = rho_int_t;
        flux.q[i][j_ghost1_top][1] = rhou_int_t - 2.0 * rho_int_t * dot_s * norm_s.x;
        flux.q[i][j_ghost1_top][2] = rhov_int_t - 2.0 * rho_int_t * dot_s * norm_s.y;
        flux.q[i][j_ghost1_top][3] = flux.q[i][j_interior_top][3];

        // Update tracked quantities for jc=jc_max+1 ghost cell
        flow.dens[i][j_ghost1_top] = flux.q[i][j_ghost1_top][0];
         if (flow.dens[i][j_ghost1_top] > 1e-10) {
             flow.xvel[i][j_ghost1_top] = flux.q[i][j_ghost1_top][1] / flow.dens[i][j_ghost1_top];
             flow.yvel[i][j_ghost1_top] = flux.q[i][j_ghost1_top][2] / flow.dens[i][j_ghost1_top];
             flow.enrg[i][j_ghost1_top] = flux.q[i][j_ghost1_top][3] / flow.dens[i][j_ghost1_top];
         } else {flow.xvel[i][j_ghost1_top]=0; flow.yvel[i][j_ghost1_top]=0; flow.enrg[i][j_ghost1_top]=0;}
         flow.vmag[i][j_ghost1_top] = std::hypot(flow.xvel[i][j_ghost1_top], flow.yvel[i][j_ghost1_top]);
         flow.pres[i][j_ghost1_top] = gamm1 * flow.dens[i][j_ghost1_top] * (flow.enrg[i][j_ghost1_top] - 0.5 * flow.vmag[i][j_ghost1_top] * flow.vmag[i][j_ghost1_top]);
         if (flow.pres[i][j_ghost1_top] <= 0) flow.pres[i][j_ghost1_top] = flow.pres[i][j_interior_top];

         double enrg_dim_g1t = flow.enrg[i][j_ghost1_top] * a_ref * a_ref;
         double vmag_dim_sq_g1t = flow.vmag[i][j_ghost1_top] * a_ref * flow.vmag[i][j_ghost1_top] * a_ref;
         double temp_dim_g1t = (enrg_dim_g1t - 0.5 * vmag_dim_sq_g1t) / cv_ref;
         flow.temp[i][j_ghost1_top] = temp_dim_g1t / T_ref;
         flow.vsnd[i][j_ghost1_top] = std::sqrt(gamma * R_ref * std::max(0.0, temp_dim_g1t)) / a_ref;
         if (flow.vsnd[i][j_ghost1_top] > 1e-10)
             flow.mach[i][j_ghost1_top] = flow.vmag[i][j_ghost1_top] / flow.vsnd[i][j_ghost1_top];
         else flow.mach[i][j_ghost1_top] = 0.0;
         if (flow.dens[i][j_ghost1_top] > 1e-10)
             flow.entr[i][j_ghost1_top] = flow.pres[i][j_ghost1_top] / std::pow(flow.dens[i][j_ghost1_top], gamma);
         else flow.entr[i][j_ghost1_top] = flow.entr[i][j_interior_top];


        // Second ghost layer
        int j_interior2_top = grid.jc_max;
        double rho_int2_t = flux.q[i][j_interior2_top][0];
        double rhou_int2_t = flux.q[i][j_interior2_top][1];
        double rhov_int2_t = flux.q[i][j_interior2_top][2];

        flux.q[i][j_ghost2_top][0] = rho_int2_t;
        flux.q[i][j_ghost2_top][1] = rhou_int2_t - 2.0 * rho_int2_t * dot_s * norm_s.x;
        flux.q[i][j_ghost2_top][2] = rhov_int2_t - 2.0 * rho_int2_t * dot_s * norm_s.y;
        flux.q[i][j_ghost2_top][3] = flux.q[i][j_interior2_top][3];

        // Update tracked quantities for jc=jc_max+2 ghost cell
         flow.dens[i][j_ghost2_top] = flux.q[i][j_ghost2_top][0];
         if (flow.dens[i][j_ghost2_top] > 1e-10) {
             flow.xvel[i][j_ghost2_top] = flux.q[i][j_ghost2_top][1] / flow.dens[i][j_ghost2_top];
             flow.yvel[i][j_ghost2_top] = flux.q[i][j_ghost2_top][2] / flow.dens[i][j_ghost2_top];
             flow.enrg[i][j_ghost2_top] = flux.q[i][j_ghost2_top][3] / flow.dens[i][j_ghost2_top];
         } else {flow.xvel[i][j_ghost2_top]=0; flow.yvel[i][j_ghost2_top]=0; flow.enrg[i][j_ghost2_top]=0;}
         flow.vmag[i][j_ghost2_top] = std::hypot(flow.xvel[i][j_ghost2_top], flow.yvel[i][j_ghost2_top]);
         flow.pres[i][j_ghost2_top] = gamm1 * flow.dens[i][j_ghost2_top] * (flow.enrg[i][j_ghost2_top] - 0.5 * flow.vmag[i][j_ghost2_top] * flow.vmag[i][j_ghost2_top]);
         if (flow.pres[i][j_ghost2_top] <= 0) flow.pres[i][j_ghost2_top] = flow.pres[i][j_interior2_top];

         double enrg_dim_g2t = flow.enrg[i][j_ghost2_top] * a_ref * a_ref;
         double vmag_dim_sq_g2t = flow.vmag[i][j_ghost2_top] * a_ref * flow.vmag[i][j_ghost2_top] * a_ref;
         double temp_dim_g2t = (enrg_dim_g2t - 0.5 * vmag_dim_sq_g2t) / cv_ref;
         flow.temp[i][j_ghost2_top] = temp_dim_g2t / T_ref;
         flow.vsnd[i][j_ghost2_top] = std::sqrt(gamma * R_ref * std::max(0.0, temp_dim_g2t)) / a_ref;
         if (flow.vsnd[i][j_ghost2_top] > 1e-10)
             flow.mach[i][j_ghost2_top] = flow.vmag[i][j_ghost2_top] / flow.vsnd[i][j_ghost2_top];
         else flow.mach[i][j_ghost2_top] = 0.0;
         if (flow.dens[i][j_ghost2_top] > 1e-10)
             flow.entr[i][j_ghost2_top] = flow.pres[i][j_ghost2_top] / std::pow(flow.dens[i][j_ghost2_top], gamma);
         else flow.entr[i][j_ghost2_top] = flow.entr[i][j_interior2_top];

    }
}

void calculate_flux() {
    // Loop over all cells, including ghost cells
    for (int ic_f = -1; ic_f <= grid.ic_max + 2; ++ic_f) {
        for (int jc_f = -1; jc_f <= grid.jc_max + 2; ++jc_f) {
            int i = ic_f + 1;
            int j = jc_f + 1;

            // Get state vector components
            double rho = flux.q[i][j][0];
            double rhou = flux.q[i][j][1];
            double rhov = flux.q[i][j][2];
            double rhoE = flux.q[i][j][3];

            // Update primitive variables first
            flow.dens[i][j] = rho;
            if (rho <= 1e-10) { // Avoid division by zero / small numbers
                 std::cerr << "Warning: Near-zero density encountered at (" << ic_f << "," << jc_f << ") in flux calculation." << std::endl;
                 flow.xvel[i][j] = 0.0;
                 flow.yvel[i][j] = 0.0;
                 flow.enrg[i][j] = 0.0;
                 flow.vmag[i][j] = 0.0;
                 flow.pres[i][j] = 0.0;
                 flow.temp[i][j] = 0.0;
                 flow.vsnd[i][j] = 1e-6;
                 flow.mach[i][j] = 0.0;
                 flow.entr[i][j] = 0.0;
            } else {
                 flow.xvel[i][j] = rhou / rho;
                 flow.yvel[i][j] = rhov / rho;
                 flow.enrg[i][j] = rhoE / rho;

                 double u = flow.xvel[i][j];
                 double v = flow.yvel[i][j];
                 flow.vmag[i][j] = std::hypot(u, v);
                 flow.pres[i][j] = gamm1 * rho * (flow.enrg[i][j] - 0.5 * flow.vmag[i][j] * flow.vmag[i][j]);
                 if (flow.pres[i][j] < 0) {
                     std::cerr << "Warning: Negative pressure calculated at (" << ic_f << "," << jc_f << ") in flux calculation. Clamping to small positive." << std::endl;
                     flow.pres[i][j] = 1e-6;
                     flow.enrg[i][j] = flow.pres[i][j]/(gamm1*rho) + 0.5*flow.vmag[i][j]*flow.vmag[i][j];
                     flux.q[i][j][3] = rho * flow.enrg[i][j];
                 }


                 double enrg_dim = flow.enrg[i][j] * a_ref * a_ref;
                 double vmag_dim_sq = flow.vmag[i][j] * a_ref * flow.vmag[i][j] * a_ref;
                 double temp_dim = (enrg_dim - 0.5 * vmag_dim_sq) / cv_ref;
                 flow.temp[i][j] = temp_dim / T_ref;
                 flow.vsnd[i][j] = std::sqrt(gamma * R_ref * std::max(0.0, temp_dim)) / a_ref; // Ensure non-negative temp_dim
                 if (flow.vsnd[i][j] <= 1e-10) {
                     flow.mach[i][j] = 0.0;
                     flow.vsnd[i][j] = 1e-6;
                 } else {
                     flow.mach[i][j] = flow.vmag[i][j] / flow.vsnd[i][j];
                 }
                 flow.entr[i][j] = flow.pres[i][j] / std::pow(rho, gamma);
            }

            // Calculate fluxes F and G
            double u = flow.xvel[i][j];
            double v = flow.yvel[i][j];
            double p = flow.pres[i][j];
            // rho, rhou, rhov, rhoE are already available

            flux.f[i][j][0] = rhou;         // rho*u
            flux.f[i][j][1] = rhou * u + p; // rho*u^2 + p
            flux.f[i][j][2] = rhou * v;     // rho*u*v
            flux.f[i][j][3] = (rhoE + p) * u;  // (rho*E + p) * u

            flux.g[i][j][0] = rhov;         // rho*v
            flux.g[i][j][1] = rhov * u;     // rho*v*u
            flux.g[i][j][2] = rhov * v + p; // rho*v^2 + p
            flux.g[i][j][3] = (rhoE + p) * v;  // (rho*E + p) * v
        }
    }
}

void calculate_residual() {
    // Loop over real cells only
    for (int ic_f = 1; ic_f <= grid.ic_max; ++ic_f) {
        for (int jc_f = 1; jc_f <= grid.jc_max; ++jc_f) {
            int i = ic_f + 1;
            int j = jc_f + 1;

            // Get node indices for cell (ic_f, jc_f)
            IntPair node_a = ijcell_to_ijnode(ic_f, jc_f, 1); // SW
            IntPair node_b = ijcell_to_ijnode(ic_f, jc_f, 2); // SE
            IntPair node_c = ijcell_to_ijnode(ic_f, jc_f, 3); // NE
            IntPair node_d = ijcell_to_ijnode(ic_f, jc_f, 4); // NW

            int ia = node_a.i + 1; int ja = node_a.j + 1;
            int ib = node_b.i + 1; int jb = node_b.j + 1;
            int ic_node = node_c.i + 1; int jc_node = node_c.j + 1;
            int id = node_d.i + 1; int jd = node_d.j + 1;

            // Calculate face delta y and delta x (used in flux integration)
            double dy_e = grid.yn[ic_node][jc_node] - grid.yn[ib][jb]; // yc - yb (East face)
            double dx_e = grid.xn[ic_node][jc_node] - grid.xn[ib][jb]; // xc - xb
            double dy_n = grid.yn[id][jd] - grid.yn[ic_node][jc_node]; // yd - yc (North face)
            double dx_n = grid.xn[id][jd] - grid.xn[ic_node][jc_node]; // xd - xc
            double dy_w = grid.yn[ia][ja] - grid.yn[id][jd]; // ya - yd (West face)
            double dx_w = grid.xn[ia][ja] - grid.xn[id][jd]; // xa - xd
            double dy_s = grid.yn[ib][jb] - grid.yn[ia][ja]; // yb - ya (South face)
            double dx_s = grid.xn[ib][jb] - grid.xn[ia][ja]; // xb - xa

            // Indices for neighboring cells (used for averaging fluxes)
            int i_e = i + 1; int i_w = i - 1;
            int j_n = j + 1; int j_s = j - 1;

            // Calculate residual for each component k=0,1,2,3
            for (int k = 0; k < 4; ++k) {
                double res_e = 0.5 * (flux.f[i][j][k] + flux.f[i_e][j][k]) * dy_e
                         - 0.5 * (flux.g[i][j][k] + flux.g[i_e][j][k]) * dx_e;

                double res_n = 0.5 * (flux.f[i][j][k] + flux.f[i][j_n][k]) * dy_n
                         - 0.5 * (flux.g[i][j][k] + flux.g[i][j_n][k]) * dx_n;

                double res_w = 0.5 * (flux.f[i][j][k] + flux.f[i_w][j][k]) * dy_w
                         - 0.5 * (flux.g[i][j][k] + flux.g[i_w][j][k]) * dx_w;

                double res_s = 0.5 * (flux.f[i][j][k] + flux.f[i][j_s][k]) * dy_s
                         - 0.5 * (flux.g[i][j][k] + flux.g[i][j_s][k]) * dx_s;

                flux.res[ic_f - 1][jc_f - 1][k] = res_e + res_n + res_w + res_s;
            }
        }
    }
}

void dissipation() {
    // Allocate temporary arrays for switches and eigenvalues
    int s2_rows = grid.ic_max + 2;
    int s2_cols = grid.jc_max + 2;
    std::vector<std::vector<double>> s2c_xi(s2_rows, std::vector<double>(s2_cols));
    std::vector<std::vector<double>> s2c_et(s2_rows, std::vector<double>(s2_cols));

    int sface_rows = grid.ic_max;
    int sface_cols = grid.jc_max;
    std::vector<std::vector<std::vector<double>>> s2f(sface_rows, std::vector<std::vector<double>>(sface_cols, std::vector<double>(4)));
    std::vector<std::vector<std::vector<double>>> s4f(sface_rows, std::vector<std::vector<double>>(sface_cols, std::vector<double>(4)));
    std::vector<std::vector<std::vector<double>>> eigf(sface_rows, std::vector<std::vector<double>>(sface_cols, std::vector<double>(4)));

    // Calculate second-order pressure sensors (switches) on cells
    // Loop over interior cells where neighbors are defined (including first layer of ghost cells)
    for (int ic_f = 0; ic_f <= grid.ic_max + 1; ++ic_f) {
        for (int jc_f = 0; jc_f <= grid.jc_max + 1; ++jc_f) {
            int i = ic_f + 1;
            int j = jc_f + 1;
            int i_e = i + 1; int i_w = i - 1;
            int j_n = j + 1; int j_s = j - 1;

            // Pressure values
            double p_c = flow.pres[i][j];
            double p_e = flow.pres[i_e][j];
            double p_w = flow.pres[i_w][j];
            double p_n = flow.pres[i][j_n];
            double p_s = flow.pres[i][j_s];

            // Second difference of pressure
            double delta2p_xi = p_e - 2.0 * p_c + p_w;
            double delta2p_et = p_n - 2.0 * p_c + p_s;

            // Denominator for normalization
            double den_xi = p_e + 2.0 * p_c + p_w;
            double den_et = p_n + 2.0 * p_c + p_s;
            den_et = den_xi;

            // Calculate switches
            s2c_xi[ic_f][jc_f] = (den_xi > 1e-10) ? (nu2 * std::abs(delta2p_xi)) / den_xi : 0.0;
            s2c_et[ic_f][jc_f] = (den_et > 1e-10) ? (nu2 * std::abs(delta2p_et)) / den_et : 0.0;
        }
    }

    // Calculate second and fourth-order switches on faces
    // Loop over real cells
    for (int ic_f = 1; ic_f <= grid.ic_max; ++ic_f) {
        for (int jc_f = 1; jc_f <= grid.jc_max; ++jc_f) {
            int i_face = ic_f - 1;
            int j_face = jc_f - 1;

            int i_cell = ic_f;
            int j_cell = jc_f;

            // Average cell switches onto faces
            s2f[i_face][j_face][0] = 0.5 * (s2c_et[i_cell][j_cell + 1] + s2c_et[i_cell][j_cell]); // North face (avg j, j+1)
            s2f[i_face][j_face][1] = 0.5 * (s2c_et[i_cell][j_cell - 1] + s2c_et[i_cell][j_cell]); // South face (avg j-1, j)
            s2f[i_face][j_face][2] = 0.5 * (s2c_xi[i_cell + 1][j_cell] + s2c_xi[i_cell][j_cell]); // East face (avg i, i+1)
            s2f[i_face][j_face][3] = 0.5 * (s2c_xi[i_cell - 1][j_cell] + s2c_xi[i_cell][j_cell]); // West face (avg i-1, i)

            // Calculate fourth-order switches
            s4f[i_face][j_face][0] = std::max(0.0, nu4 - s2f[i_face][j_face][0]); // North
            s4f[i_face][j_face][1] = std::max(0.0, nu4 - s2f[i_face][j_face][1]); // South
            s4f[i_face][j_face][2] = std::max(0.0, nu4 - s2f[i_face][j_face][2]); // East
            s4f[i_face][j_face][3] = std::max(0.0, nu4 - s2f[i_face][j_face][3]); // West
        }
    }

    // Calculate eigenvalues (spectral radius scaled by face area - implicit here) on faces
    // Loop over real cells
    for (int ic_f = 1; ic_f <= grid.ic_max; ++ic_f) {
        for (int jc_f = 1; jc_f <= grid.jc_max; ++jc_f) {
            int i_face = ic_f - 1;
            int j_face = jc_f - 1;

            int i = ic_f + 1;
            int j = jc_f + 1;

            // Get normal vectors for the four faces of cell (ic_f, jc_f)
            DoublePair nn = normal(ic_f, jc_f, 1); // North
            DoublePair ns = normal(ic_f, jc_f, 2); // South
            DoublePair ne = normal(ic_f, jc_f, 3); // East
            DoublePair nw = normal(ic_f, jc_f, 4); // West

            // Get flow properties at cell center
            double u = flow.xvel[i][j];
            double v = flow.yvel[i][j];
            double a = flow.vsnd[i][j];

            // Calculate eigenvalues (|V.n| + a) for each face
            eigf[i_face][j_face][0] = std::abs(u * nn.x + v * nn.y) + a; // North
            eigf[i_face][j_face][1] = std::abs(u * ns.x + v * ns.y) + a; // South
            eigf[i_face][j_face][2] = std::abs(u * ne.x + v * ne.y) + a; // East
            eigf[i_face][j_face][3] = std::abs(u * nw.x + v * nw.y) + a; // West
        }
    }

    // Calculate final dissipation term
    // Loop over real cells
    for (int ic_f = 1; ic_f <= grid.ic_max; ++ic_f) {
        for (int jc_f = 1; jc_f <= grid.jc_max; ++jc_f) {
            int i_diss = ic_f - 1;
            int j_diss = jc_f - 1;

            int i = ic_f + 1;
            int j = jc_f + 1;

            // Indices for neighbors
            int i_e = i + 1; int i_w = i - 1; int i_e2 = i + 2; int i_w2 = i - 2;
            int j_n = j + 1; int j_s = j - 1; int j_n2 = j + 2; int j_s2 = j - 2;

            // Face lengths for cell (ic_f, jc_f)
            double len_n = length(ic_f, jc_f, 1);
            double len_s = length(ic_f, jc_f, 2);
            double len_e = length(ic_f, jc_f, 3);
            double len_w = length(ic_f, jc_f, 4);

            // Switches and eigenvalues for the faces of cell (ic_f, jc_f)
            int i_face = ic_f - 1;
            int j_face = jc_f - 1;

            double s2f_n = s2f[i_face][j_face][0]; double s4f_n = s4f[i_face][j_face][0]; double eigf_n = eigf[i_face][j_face][0];
            double s2f_s = s2f[i_face][j_face][1]; double s4f_s = s4f[i_face][j_face][1]; double eigf_s = eigf[i_face][j_face][1];
            double s2f_e = s2f[i_face][j_face][2]; double s4f_e = s4f[i_face][j_face][2]; double eigf_e = eigf[i_face][j_face][2];
            double s2f_w = s2f[i_face][j_face][3]; double s4f_w = s4f[i_face][j_face][3]; double eigf_w = eigf[i_face][j_face][3];

            // Calculate dissipation for each component k=0,1,2,3
            for (int k = 0; k < 4; ++k) {
                // Second-order terms (difference across faces)
                double d2_e = s2f_e * len_e * eigf_e * (flux.q[i_e][j][k] - flux.q[i][j][k]);
                double d2_w = s2f_w * len_w * eigf_w * (flux.q[i][j][k] - flux.q[i_w][j][k]);
                double d2_n = s2f_n * len_n * eigf_n * (flux.q[i][j_n][k] - flux.q[i][j][k]);
                double d2_s = s2f_s * len_s * eigf_s * (flux.q[i][j][k] - flux.q[i][j_s][k]);

                // Fourth-order terms (difference of second differences across faces)
                double lap_i   = flux.q[i_e][j][k] - 2.0 * flux.q[i][j][k] + flux.q[i_w][j][k];
                double lap_ie  = flux.q[i_e2][j][k] - 2.0 * flux.q[i_e][j][k] + flux.q[i][j][k];
                double lap_iw  = flux.q[i][j][k] - 2.0 * flux.q[i_w][j][k] + flux.q[i_w2][j][k];

                double lap_j   = flux.q[i][j_n][k] - 2.0 * flux.q[i][j][k] + flux.q[i][j_s][k];
                double lap_jn  = flux.q[i][j_n2][k] - 2.0 * flux.q[i][j_n][k] + flux.q[i][j][k];
                double lap_js  = flux.q[i][j][k] - 2.0 * flux.q[i][j_s][k] + flux.q[i][j_s2][k];

                double d4_e = s4f_e * len_e * eigf_e * (lap_ie - lap_i);
                double d4_w = s4f_w * len_w * eigf_w * (lap_i - lap_iw);
                double d4_n = s4f_n * len_n * eigf_n * (lap_jn - lap_j);
                double d4_s = s4f_s * len_s * eigf_s * (lap_j - lap_js);

                flux.dis[i_diss][j_diss][k] = (d2_e - d2_w + d2_n - d2_s) - (d4_e - d4_w + d4_n - d4_s);
            }
        }
    }
}

void rk4() {
    timing_data.start_time = std::chrono::high_resolution_clock::now();
    std::cout << "Running rk4..." << std::endl;

    const std::vector<double> a_vals = {0.25, 1.0/3.0, 0.5, 1.0};
    const int n_stages = 4;

    int rows = grid.ic_max;
    int cols = grid.jc_max;
    std::vector<std::vector<std::vector<double>>> q_old(rows, std::vector<std::vector<double>>(cols, std::vector<double>(4)));
    std::vector<std::vector<std::vector<double>>> res_dis_old(rows, std::vector<std::vector<double>>(cols, std::vector<double>(4)));
    std::vector<std::vector<std::vector<double>>> res_dis_err(rows, std::vector<std::vector<double>>(cols, std::vector<double>(4))); // For convergence check

    std::cout << "Applying initial BCs and calculating initial residual/dissipation..." << std::endl;
    bcinout();
    bcwall();
    calculate_flux();
    calculate_residual();
    dissipation();

    for (int ic_f = 1; ic_f <= grid.ic_max; ++ic_f) {
        for (int jc_f = 1; jc_f <= grid.jc_max; ++jc_f) {
            int i = ic_f + 1;
            int j = jc_f + 1;
            int i_real = ic_f - 1;
            int j_real = jc_f - 1;
            for (int k = 0; k < 4; ++k) {
                q_old[i_real][j_real][k] = flux.q[i][j][k];
                res_dis_old[i_real][j_real][k] = flux.res[i_real][j_real][k] - flux.dis[i_real][j_real][k];
            }
        }
    }

    // Open residual output file
    std::ofstream res_file(res_str);
    if (!res_file) {
        throw std::runtime_error("Error opening residual file: " + res_str);
    }
    res_file << std::scientific << std::setprecision(15);
    res_file << "iter,rho,rho_u,rho_v,rho_e,err_rho,err_rho_u,err_rho_v,err_rho_e\n";

    // Main Time Stepping Loop
    int iter = 0;
    double max_res_dis_err_val = std::numeric_limits<double>::max();

    for (iter = 1; iter <= max_iter; ++iter) {

        dissipation();

        for (int stage = 0; stage < n_stages; ++stage) {
            for (int ic_f = 1; ic_f <= grid.ic_max; ++ic_f) {
                for (int jc_f = 1; jc_f <= grid.jc_max; ++jc_f) {
                    int i = ic_f + 1;
                    int j = jc_f + 1;
                    int i_real = ic_f - 1;
                    int j_real = jc_f - 1;

                    double area_ij = grid.area[i][j];
                    if (area_ij <= 1e-12) {
                         throw std::runtime_error("Zero or negative cell area encountered in RK4 update.");
                    }
                    double dt_over_area = grid.dt_min / area_ij;

                    for (int k = 0; k < 4; ++k) {
                        double residual_term = flux.res[i_real][j_real][k];
                        double dissipation_term = flux.dis[i_real][j_real][k];
                        flux.q[i][j][k] = q_old[i_real][j_real][k] - a_vals[stage] * dt_over_area * (residual_term - dissipation_term);
                    }
                }
            }

            // Apply boundary conditions to the updated q^(k+1)
            bcinout();
            bcwall();

            // Recalculate fluxes and residual based on the updated q^(k+1) -> R(q^(k+1))
            calculate_flux();
            calculate_residual();

        }

        max_res_dis_err_val = 0.0;
        for (int ic_f = 1; ic_f <= grid.ic_max; ++ic_f) {
            for (int jc_f = 1; jc_f <= grid.jc_max; ++jc_f) {
                int i_real = ic_f - 1;
                int j_real = jc_f - 1;
                for (int k = 0; k < 4; ++k) {
                    double res_dis_new = flux.res[i_real][j_real][k] - flux.dis[i_real][j_real][k]; // R(q^(n+1)) - D(q^n)
                    res_dis_err[i_real][j_real][k] = res_dis_old[i_real][j_real][k] - res_dis_new;
                    // Update max error
                    double current_err = std::abs(res_dis_err[i_real][j_real][k]);
                    if (current_err > max_res_dis_err_val) {
                        max_res_dis_err_val = current_err;
                    }
                }
            }
        }


        // Write residuals to file (using Res(q^(n+1)) - Dis(q^n))
        double max_res1 = max_abs_res_dis(1);
        double max_res2 = max_abs_res_dis(2);
        double max_res3 = max_abs_res_dis(3);
        double max_res4 = max_abs_res_dis(4);
        double max_err1 = max_abs_vec3d(res_dis_err, 1);
        double max_err2 = max_abs_vec3d(res_dis_err, 2);
        double max_err3 = max_abs_vec3d(res_dis_err, 3);
        double max_err4 = max_abs_vec3d(res_dis_err, 4);

        res_file << iter << ","
                 << max_res1 << "," << max_res2 << "," << max_res3 << "," << max_res4 << ","
                 << max_err1 << "," << max_err2 << "," << max_err3 << "," << max_err4 << "\n";

         if (iter % 100 == 0) {
             std::cout << "Iter: " << iter << ", Max Err: " << max_res_dis_err_val
                       << ", Res(rho): " << max_res1 << std::endl;
         }


        // Check for convergence
        if (max_res_dis_err_val <= res_tol) {
            std::cout << "\nConvergence reached after " << iter << " iterations." << std::endl;
            std::cout << "Max residual error: " << max_res_dis_err_val << std::endl;
            break; // Exit loop
        }

        // Prepare for next iteration: q_old = q^(n+1), res_dis_old = R(q^(n+1)) - D(q^n)
        for (int ic_f = 1; ic_f <= grid.ic_max; ++ic_f) {
            for (int jc_f = 1; jc_f <= grid.jc_max; ++jc_f) {
                int i = ic_f + 1;
                int j = jc_f + 1;
                int i_real = ic_f - 1;
                int j_real = jc_f - 1;
                for (int k = 0; k < 4; ++k) {
                    q_old[i_real][j_real][k] = flux.q[i][j][k];
                    res_dis_old[i_real][j_real][k] = flux.res[i_real][j_real][k] - flux.dis[i_real][j_real][k];
                }
            }
        }

    }

    res_file.close();

    if (iter > max_iter) {
         std::cout << "\nMaximum iterations (" << max_iter << ") reached without convergence." << std::endl;
         std::cout << "Final max residual error: " << max_res_dis_err_val << std::endl;
    }


    // Post-Processing: Calculate Forces
    std::cout << "Calculating forces..." << std::endl;
    bcinout();
    bcwall();
    calculate_flux();

    std::ofstream frc_file(frc_str);
     if (!frc_file) {
        throw std::runtime_error("Error opening force file: " + frc_str);
    }
    frc_file << std::scientific << std::setprecision(15);
    frc_file << "dist,fp_x,fp_y\n";

    // Force on the bottom wall
    for (int ic_f = 1; ic_f <= grid.ic_max; ++ic_f) {
        int i = ic_f + 1;
        int j_wall_cell = 2;

        double p_wall = flow.pres[i][j_wall_cell];

        DoublePair nn_wall = normal(ic_f, 0, 1);
        double len_wall = length(ic_f, 0, 1);

        double fp_x = -p_wall * (len_wall * l_ref) * nn_wall.x;
        double fp_y = -p_wall * (len_wall * l_ref) * nn_wall.y;

        // Get x-coordinate for plotting
        double x_dist = grid.xn[ic_f + 1][1 + 1];

        frc_file << x_dist << "," << fp_x << "," << fp_y << "\n";
    }
    frc_file.close();


    timing_data.end_time = std::chrono::high_resolution_clock::now();
    timing_data.elapsed_seconds = timing_data.end_time - timing_data.start_time;
    std::cout << "Rk4 took " << timing_data.elapsed_seconds.count() << " seconds" << std::endl;
}

void plt() {
    timing_data.start_time = std::chrono::high_resolution_clock::now();
    std::cout << "Running plt..." << std::endl;

    // Allocate arrays for nodal values (size in_max x jn_max)
    int node_rows = grid.in_max;
    int node_cols = grid.jn_max;
    std::vector<std::vector<std::vector<double>>> qn(node_rows, std::vector<std::vector<double>>(node_cols, std::vector<double>(4)));
    std::vector<std::vector<double>> mn(node_rows, std::vector<double>(node_cols));

    // Average cell-centered values to nodes
    // Loop over interior nodes
    for (int jn_f = 1; jn_f <= grid.jn_max; ++jn_f) {
        for (int in_f = 1; in_f <= grid.in_max; ++in_f) {
            int i_node = in_f - 1;
            int j_node = jn_f - 1;

            int i_c1 = in_f;     int j_c1 = jn_f;     // Cell SW relative to node
            int i_c2 = in_f + 1; int j_c2 = jn_f;     // Cell SE relative to node
            int i_c3 = in_f;     int j_c3 = jn_f + 1; // Cell NW relative to node
            int i_c4 = in_f + 1; int j_c4 = jn_f + 1; // Cell NE relative to node

            // Average q and mach from the four surrounding cells
            for (int k = 0; k < 4; ++k) {
                qn[i_node][j_node][k] = 0.25 * (flux.q[i_c1][j_c1][k] + flux.q[i_c2][j_c2][k] +
                                                flux.q[i_c3][j_c3][k] + flux.q[i_c4][j_c4][k]);
            }
            mn[i_node][j_node] = 0.25 * (flow.mach[i_c1][j_c1] + flow.mach[i_c2][j_c2] +
                                         flow.mach[i_c3][j_c3] + flow.mach[i_c4][j_c4]);
        }
    }

    // Write Plot File
    std::ofstream plt_file(plt_str);
     if (!plt_file) {
        throw std::runtime_error("Error opening Tecplot file: " + plt_str);
    }
    plt_file << std::scientific << std::setprecision(8);

    plt_file << "TITLE = \"2D Euler Solution\"\n";
    plt_file << "VARIABLES = \"X\", \"Y\", \"Rho\", \"RhoU\", \"RhoV\", \"RhoE\", \"Mach\"\n";
    plt_file << "ZONE F=POINT, et=quadrilateral, n=" << grid.in_max * grid.jn_max
             << ", e=" << grid.ic_max * grid.jc_max << ", dim_x=" << grid.in_max << ", dim_y=" << grid.jn_max << "\n";

    // Write nodal data
    for (int jn_f = 1; jn_f <= grid.jn_max; ++jn_f) {
        for (int in_f = 1; in_f <= grid.in_max; ++in_f) {
            int i_node_arr = in_f - 1;
            int j_node_arr = jn_f - 1;
            int i_node_coord = in_f + 1;
            int j_node_coord = jn_f + 1;

            plt_file << grid.xn[i_node_coord][j_node_coord] << " "
                     << grid.yn[i_node_coord][j_node_coord] << " "
                     << qn[i_node_arr][j_node_arr][0] << " " // rho
                     << qn[i_node_arr][j_node_arr][1] << " " // rho_u
                     << qn[i_node_arr][j_node_arr][2] << " " // rho_v
                     << qn[i_node_arr][j_node_arr][3] << " " // rho_e
                     << mn[i_node_arr][j_node_arr] << "\n";   // mach
        }
    }

    plt_file.close();

    timing_data.end_time = std::chrono::high_resolution_clock::now();
    timing_data.elapsed_seconds = timing_data.end_time - timing_data.start_time;
    std::cout << "Plt took " << timing_data.elapsed_seconds.count() << " seconds" << std::endl;
}


int main() {
    std::cout << "--- Starting Grid Generation ---" << std::endl;
    GridData grid;

    allocate_grids(grid);

    algebraic_grid(grid);

    elliptic_grid(grid);

    std::cout << "\n--- Grid generation complete ---" << std::endl;

    std::cout << "--- Starting 2D Euler Solver ---" << std::endl;
    auto overall_start = std::chrono::high_resolution_clock::now();

    try {
        startup();

        allocation();

        ghost();

        get_area();

        initializer();

        timestep();

        rk4();

        plt();

    } catch (const std::exception& e) {
        std::cerr << "\n*** ERROR: An exception occurred: " << e.what() << " ***" << std::endl;
        return 1;
    } catch (...) {
         std::cerr << "\n*** ERROR: An unknown exception occurred. ***" << std::endl;
         return 1;
    }


    auto overall_end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> overall_elapsed = overall_end - overall_start;
    std::cout << "\n--- Solver Finished ---" << std::endl;
    std::cout << "Total execution time: " << overall_elapsed.count() << " seconds" << std::endl;

    return 0;
}