#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>

#include <mathlib/physics/electron_positron_cold_bridge.hpp>

int main() {
    try {
        using namespace mathlib;
        auto const start = std::chrono::steady_clock::now();
        ElectronPositronColdBridge<double> const bridge(1e28, 1e32);
        auto const elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::cout << std::setprecision(17) << bridge << "\nconstruction_seconds=" << elapsed << '\n';
        double const n = 1e30;
        for (double const T : {0., 1., 1000., 1005., 2000.}) {
            auto const state = bridge(n, T);
            // Heat capacity per volume is du/dT at fixed net electron density.
            std::cout << "T=" << T << " K, P=" << state.pressure.value
                      << " dyn/cm^2, s=" << state.entropyDensity.value
                      << " erg/(cm^3 K), cv=" << state.energyDensity.derivative({0, 1})
                      << " erg/(cm^3 K), thermal_f=" << bridge.thermalFreeEnergyDensity(n, T)
                      << " erg/cm^3\n";
        }
        return 0;
    } catch (std::exception const &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
