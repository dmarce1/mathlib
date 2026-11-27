#include <cmath>
#include <iostream>
#include <limits>
#include <string>

#include <mathlib/physics/periodic_table.hpp>
#include "../test_support.hpp"

namespace {

using mathlib::physics::PeriodicTable;

constexpr bool completeTable() {
    auto const& elements = PeriodicTable::elements();
    if (elements.size() != 118) {
        return false;
    }
    for (size_t i = 0; i < elements.size(); ++i) {
        auto const& element = elements[i];
        if (element.atomicNumber != i + 1 || element.atomicMass <= 0 || element.name.empty() ||
            element.symbol.empty() || PeriodicTable::find(element.atomicNumber) != &element ||
            PeriodicTable::find(element.name) != &element ||
            PeriodicTable::find(element.symbol) != &element) {
            return false;
        }
    }
    return true;
}

static_assert(completeTable());
static_assert(PeriodicTable::find("hYDROGEN")->atomicNumber == 1);
static_assert(PeriodicTable::find("hE")->atomicNumber == 2);
static_assert(PeriodicTable::find("CARBON")->atomicMass == 12.011);
static_assert(PeriodicTable::find("oXyGeN")->atomicMass == 15.999);
static_assert(PeriodicTable::find("ALUMINUM") == PeriodicTable::find("aluminium"));
static_assert(PeriodicTable::find("cesium") == PeriodicTable::find("CAESIUM"));
static_assert(PeriodicTable::find("sulphur") == PeriodicTable::find("SULFUR"));
static_assert(PeriodicTable::find("Tc")->isMassNumber);
static_assert(!PeriodicTable::find("U")->isMassNumber);
static_assert(PeriodicTable::find(0U) == nullptr);
static_assert(PeriodicTable::find(119U) == nullptr);
static_assert(PeriodicTable::find("") == nullptr);
static_assert(PeriodicTable::find("carbon12") == nullptr);

std::string alternateCase(std::string_view value) {
    std::string result(value);
    for (size_t i = 0; i < result.size(); ++i) {
        char& letter = result[i];
        if (i % 2 == 0 && letter >= 'a' && letter <= 'z') {
            letter = char(letter - ('a' - 'A'));
        } else if (i % 2 != 0 && letter >= 'A' && letter <= 'Z') {
            letter = char(letter + ('a' - 'A'));
        }
    }
    return result;
}

}    // namespace

int main() {
    unsigned massNumberCount = 0;
    for (auto const& element : PeriodicTable::elements()) {
        test::check(PeriodicTable::find(alternateCase(element.name)) == &element,
            "mixed-case full name lookup");
        test::check(PeriodicTable::find(alternateCase(element.symbol)) == &element,
            "mixed-case symbol lookup");
        test::check(std::isfinite(element.atomicMass), "atomic masses are finite");
        if (element.isMassNumber) {
            ++massNumberCount;
            test::check(std::floor(element.atomicMass) == element.atomicMass,
                "representative isotope mass numbers are integers");
        }
    }
    test::check(massNumberCount == 34, "84 standard weights and 34 isotope mass numbers");
    test::check(PeriodicTable::find("Zr")->atomicMass == 91.222,
        "zirconium uses the revised 2024 standard weight");
    test::check(PeriodicTable::find("Tc")->atomicMass == 97,
        "technetium uses the first CIAAW representative isotope");
    test::check(PeriodicTable::find("Og")->atomicMass == 294,
        "the last element has a representative mass number");
    for (std::string const value : {"hydro", "Hydrogenium", "C12", " H", "He ", "\xFF"}) {
        test::check(PeriodicTable::find(value) == nullptr, "invalid names are rejected");
    }
    test::check(PeriodicTable::find(std::numeric_limits<unsigned>::max()) == nullptr,
        "out-of-range atomic numbers are rejected");
    std::cout << "All 118 elements support constexpr and mixed-case name/symbol lookup.\n";
}
