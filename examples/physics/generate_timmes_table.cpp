#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <mathlib/physics/timmes_helmholtz.hpp>

// Reproduce the Timmes grid, retaining the free-energy and total particle
// density blocks. Pressure and chemical potential come from the free energy.
// Optional row bounds are for short checks; only [0,201) is a complete table.
// All sampling must succeed before the output file is replaced.
int main(int argc, char **argv) {
    using std::size_t;
    using Entry = mathlib::TimmesHelmholtzEntry<double>;
    auto const started = std::chrono::steady_clock::now();
    try {
        if (argc < 2 || argc > 6) {
            throw std::invalid_argument(
                "Usage: mathlib_generate_timmes_table OUTPUT [THREADS=1] [FIRST_T_ROW=0] [T_ROWS=201] [--resume]");
        }
        std::filesystem::path const output = argv[1];
        size_t const workers = argc > 2 ? std::stoull(argv[2]) : 1;
        size_t const first = argc > 3 ? std::stoull(argv[3]) : 0;
        size_t const rows = argc > 4 ? std::stoull(argv[4]) : 201 - std::min(first, size_t(201));
        bool const resume = argc > 5 && std::string(argv[5]) == "--resume";
        if (argc > 5 && !resume) {
            throw std::invalid_argument("The final argument must be --resume");
        }
        if (workers == 0 || workers > 12 || first >= 201 || rows == 0 || rows > 201 - first) {
            throw std::invalid_argument("Require 1..12 threads and a nonempty temperature-row range within [0,201)");
        }
        constexpr size_t densities = 541;
        size_t const count = densities * rows;
        std::vector<Entry> entries(count);
        std::vector<unsigned char> sampled(count);
        std::atomic<size_t> next{}, complete{};
        std::atomic<bool> failed{};
        std::mutex errorMutex;
        std::string error;
        auto checkpoint = output;
        checkpoint += ".checkpoint";
        if (resume) {
            // Resume is explicit: after a numerical-method change, the caller
            // must first establish that previously accepted samples remain valid.
            std::ifstream saved(checkpoint);
            std::string signature;
            size_t savedFirst{}, savedRows{};
            if (!(saved >> signature >> savedFirst >> savedRows) || signature != "mathlib_timmes_13_v1" ||
                savedFirst != first || savedRows != rows) {
                throw std::runtime_error("Missing or incompatible generation checkpoint");
            }
            size_t point;
            while (saved >> point) {
                if (point >= count || sampled[point]) {
                    throw std::runtime_error("Invalid checkpoint point index");
                }
                auto read = [&](auto &values) {
                    for (double &value : values) {
                        if (!(saved >> value) || !std::isfinite(value)) {
                            throw std::runtime_error("Invalid checkpoint value");
                        }
                    }
                };
                read(entries[point].freeEnergy);
                read(entries[point].numberDensitySum);
                sampled[point] = 1;
                ++complete;
            }
            if (!saved.eof()) {
                throw std::runtime_error("Malformed generation checkpoint");
            }
        }
        std::cout << "grid=541x201 log10_step=0.05 temperature_rows=[" << first << ',' << first + rows
            << ") points=" << count << " threads=" << workers
            << " constants=Timmes_distributed complete_grid=" << (rows == 201)
            << " resumed_points=" << complete.load() << '\n' << std::flush;
        std::vector<std::jthread> threads;
        for (size_t worker = 0; worker < workers; ++worker) {
            threads.emplace_back([&] {
                while (!failed.load()) {
                    size_t const point = next.fetch_add(1);
                    if (point >= count) {
                        break;
                    }
                    if (sampled[point]) {
                        continue;
                    }
                    size_t const i = point % densities;
                    size_t const j = first + point / densities;
                    // Match the original double-precision powers and indexing.
                    double const d = std::pow(10.0, -12.0 + double(i) * (27.0 / 540.0));
                    double const T = std::pow(10.0, 3.0 + double(j) * (10.0 / 200.0));
                    try {
                        entries[point] = mathlib::timmesHelmholtzEntry(d, T);
                        sampled[point] = 1;
                        ++complete;
                    } catch (std::exception const &exception) {
                        std::lock_guard lock(errorMutex);
                        if (error.empty()) {
                            std::ostringstream message;
                            message << std::setprecision(17) << "i=" << i << " j=" << j
                                << " rhoYe=" << d << " T=" << T << ": " << exception.what();
                            error = message.str();
                        }
                        failed = true;
                    }
                }
            });
        }
        auto reported = started;
        while (complete.load() < count && !failed.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            auto const now = std::chrono::steady_clock::now();
            if (now - reported >= std::chrono::seconds(10)) {
                std::cout << "completed=" << complete.load() << '/' << count << " elapsed_seconds="
                    << std::chrono::duration<double>(now - started).count() << '\n' << std::flush;
                reported = now;
            }
        }
        threads.clear(); // Join before reading the entries or reporting a failure.
        if (failed) {
            // A checkpoint is deliberately not in the table format: an
            // unresolved point must never look like a completed EOS table.
            auto pending = checkpoint;
            pending += ".partial";
            std::ofstream saved(pending);
            saved.exceptions(std::ios::badbit | std::ios::failbit);
            saved << "mathlib_timmes_13_v1 " << first << ' ' << rows << '\n'
                << std::scientific << std::setprecision(17);
            for (size_t point = 0; point < count; ++point) {
                if (sampled[point]) {
                    saved << point;
                    for (double value : entries[point].freeEnergy) {
                        saved << ' ' << value;
                    }
                    for (double value : entries[point].numberDensitySum) {
                        saved << ' ' << value;
                    }
                    saved << '\n';
                }
            }
            saved.close();
            std::filesystem::rename(pending, checkpoint);
            std::cerr << "checkpoint=" << checkpoint << " resolved_points=" << complete.load() << '\n';
            throw std::runtime_error(error);
        }
        auto temporary = output;
        temporary += ".partial";
        std::ofstream file(temporary);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file << std::uppercase << std::scientific << std::setprecision(16);
        auto writeBlock = [&](auto member) {
            for (auto const &entry : entries) {
                file << ' ';
                for (double const value : entry.*member) {
                    if (!std::isfinite(value)) {
                        throw std::runtime_error("A table entry is nonfinite");
                    }
                    std::ostringstream formatted;
                    formatted << std::uppercase << std::scientific << std::setprecision(16) << value;
                    std::string field = formatted.str();
                    size_t const exponent = field.find('E');
                    if (field.size() - exponent - 2 == 2) {
                        field.insert(exponent + 2, 1, '0');
                    }
                    file << std::setw(26) << field;
                }
                file << '\n';
            }
        };
        writeBlock(&Entry::freeEnergy);
        writeBlock(&Entry::numberDensitySum);
        file.close();
        std::filesystem::rename(temporary, output);
        std::cout << "written=" << output << " points=" << count << " lines=" << 2 * count
            << " bytes=" << std::filesystem::file_size(output) << " elapsed_seconds="
            << std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count() << '\n';
        return 0;
    } catch (std::exception const &error) {
        std::cerr << "Table generation failed: " << error.what() << '\n';
        return 1;
    }
}
