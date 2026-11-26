#include <chrono>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>

#include <mathlib/physics/electron_positron_table.hpp>
#include <mathlib/physics/physical_constants.hpp>

// Build once, then report the actual accepted table size. The full Timmes
// domain is deliberately not a CTest: convergence can be expensive, and a
// failed direct derivative evaluation or refinement limit is reported as such.
// Usage: mathlib_helmholtz_table_size [timmes|local] [rtol] [max_cells] [max_depth]
int main(int argc, char **argv) {
    using namespace mathlib;
    using Eos = ElectronPositronTable<double>;
    auto const start = std::chrono::steady_clock::now();
    try {
        std::string const domain = argc > 1 ? argv[1] : "timmes";
        if (argc > 5 || (domain != "timmes" && domain != "local")) {
            throw std::invalid_argument("Usage: mathlib_helmholtz_table_size [timmes|local] [rtol] [max_cells] [max_depth]");
        }
        ElectronPositronTableOptions<double> options;
        if (argc > 2) {
            options.relativeTolerance = std::stod(argv[2]);
        }
        options.refinement.maxCells = argc > 3 ? std::stoull(argv[3]) : 100000;
        // Raw coordinates spanning 27 decades need more than the generic
        // default 30 bisections even before local accuracy is considered.
        options.refinement.maxDepth = argc > 4 ? std::stoull(argv[4]) : 256;
        // Timmes' table coordinate is rho*Ye, not rho alone. Its conventional
        // numerical CGS conversion is n = N_A * rho*Ye. Use the current exact
        // Avogadro constant rather than the historical code's older CODATA value.
        double const N_A = double(physical_constants::N_A);
        Eos::Point const lower = domain == "timmes" ? Eos::Point{N_A * 1e-12, 1e3} : Eos::Point{1e26, 8e8};
        Eos::Point const upper = domain == "timmes" ? Eos::Point{N_A * 1e15, 1e13} : Eos::Point{2e26, 1.2e9};
        std::cout << std::setprecision(12) << "domain=" << domain
            << " n=[" << lower[0] << ", " << upper[0] << "] cm^-3"
            << " T=[" << lower[1] << ", " << upper[1] << "] K\n"
            << "relative_tolerance=" << options.relativeTolerance
            << " absolute_tolerances=0 max_cells=" << options.refinement.maxCells
            << " max_depth=" << options.refinement.maxDepth << '\n' << std::flush;
        Eos const table(lower, upper, options);
        double const seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        auto const &tree = table.interpolation();
        std::cout << "unique_corner_points=" << tree.pointCount()
            << " leaf_cells=" << tree.leafCount() << " tree_nodes=" << tree.treeNodeCount()
            << " depth=" << tree.maxDepth() << " max_normalized_error=" << tree.maximumEstimatedError()
            << " build_seconds=" << seconds << '\n';
        std::map<size_t, size_t> histogram;
        for (auto const &cell : tree.leaves()) {
            ++histogram[cell.depth];
        }
        for (auto const &[depth, count] : histogram) {
            std::cout << "depth=" << depth << " leaf_cells=" << count << '\n';
        }
        return 0;
    } catch (std::exception const &error) {
        double const seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::cerr << "No converged table: " << error.what() << " (elapsed_seconds=" << seconds << ")\n";
        return 1;
    }
}
