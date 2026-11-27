#pragma once

#include <array>
#include <cstddef>
#include <string_view>

namespace mathlib::physics {

struct Element {
    unsigned atomicNumber;      // Number of protons in the nucleus.
    std::string_view symbol;    // IUPAC chemical symbol with conventional capitalization.
    std::string_view name;      // Full IUPAC element name in lower case.
    // Mean atomic mass in u, or a representative mass number; see isMassNumber.
    double atomicMass;
    bool isMassNumber;    // True when atomicMass is an isotope mass-number approximation.
};

// CIAAW Abridged Standard Atomic Weights 2024, without the tabulated uncertainties:
// https://ciaaw.org/abridged-atomic-weights.htm
// Elements without a standard atomic weight use the first isotope listed by CIAAW:
// https://ciaaw.org/radioactive-elements.htm (29 March 2022, NUBASE2020).
// These integer mass numbers approximate atomic masses in u; they are not standard
// atomic weights or measured isotope masses. The first-listed choice is arbitrary
// when CIAAW lists multiple candidates and does not assert a unique longest half-life.
class PeriodicTable {
public:
    static constexpr Element const* find(unsigned atomicNumber) noexcept {
        return atomicNumber >= 1 && atomicNumber <= elements_.size() ?
            &elements_[atomicNumber - 1] :
            nullptr;
    }

    // ASCII case-insensitive exact name/symbol lookup; unknown inputs return nullptr.
    static constexpr Element const* find(std::string_view nameOrSymbol) noexcept {
        if (equalIgnoringCase(nameOrSymbol, "aluminum")) {
            return find(13);
        }
        if (equalIgnoringCase(nameOrSymbol, "cesium")) {
            return find(55);
        }
        if (equalIgnoringCase(nameOrSymbol, "sulphur")) {
            return find(16);
        }
        for (auto const& element : elements_) {
            if (equalIgnoringCase(nameOrSymbol, element.symbol) ||
                equalIgnoringCase(nameOrSymbol, element.name)) {
                return &element;
            }
        }
        return nullptr;
    }

    static constexpr std::array<Element, 118> const& elements() noexcept {
        return elements_;
    }

private:
    static constexpr char lower(char value) noexcept {
        return value >= 'A' && value <= 'Z' ? char(value + ('a' - 'A')) : value;
    }

    static constexpr bool equalIgnoringCase(
        std::string_view left, std::string_view right) noexcept {
        if (left.size() != right.size()) {
            return false;
        }
        for (size_t i = 0; i < left.size(); ++i) {
            if (lower(left[i]) != lower(right[i])) {
                return false;
            }
        }
        return true;
    }

    inline static constexpr std::array<Element, 118> elements_{{
        {1, "H", "hydrogen", 1.0080, false},
        {2, "He", "helium", 4.0026, false},
        {3, "Li", "lithium", 6.94, false},
        {4, "Be", "beryllium", 9.0122, false},
        {5, "B", "boron", 10.81, false},
        {6, "C", "carbon", 12.011, false},
        {7, "N", "nitrogen", 14.007, false},
        {8, "O", "oxygen", 15.999, false},
        {9, "F", "fluorine", 18.998, false},
        {10, "Ne", "neon", 20.180, false},
        {11, "Na", "sodium", 22.990, false},
        {12, "Mg", "magnesium", 24.305, false},
        {13, "Al", "aluminium", 26.982, false},
        {14, "Si", "silicon", 28.085, false},
        {15, "P", "phosphorus", 30.974, false},
        {16, "S", "sulfur", 32.06, false},
        {17, "Cl", "chlorine", 35.45, false},
        {18, "Ar", "argon", 39.95, false},
        {19, "K", "potassium", 39.098, false},
        {20, "Ca", "calcium", 40.078, false},
        {21, "Sc", "scandium", 44.956, false},
        {22, "Ti", "titanium", 47.867, false},
        {23, "V", "vanadium", 50.942, false},
        {24, "Cr", "chromium", 51.996, false},
        {25, "Mn", "manganese", 54.938, false},
        {26, "Fe", "iron", 55.845, false},
        {27, "Co", "cobalt", 58.933, false},
        {28, "Ni", "nickel", 58.693, false},
        {29, "Cu", "copper", 63.546, false},
        {30, "Zn", "zinc", 65.38, false},
        {31, "Ga", "gallium", 69.723, false},
        {32, "Ge", "germanium", 72.630, false},
        {33, "As", "arsenic", 74.922, false},
        {34, "Se", "selenium", 78.971, false},
        {35, "Br", "bromine", 79.904, false},
        {36, "Kr", "krypton", 83.798, false},
        {37, "Rb", "rubidium", 85.468, false},
        {38, "Sr", "strontium", 87.62, false},
        {39, "Y", "yttrium", 88.906, false},
        {40, "Zr", "zirconium", 91.222, false},
        {41, "Nb", "niobium", 92.906, false},
        {42, "Mo", "molybdenum", 95.95, false},
        {43, "Tc", "technetium", 97.0, true},
        {44, "Ru", "ruthenium", 101.07, false},
        {45, "Rh", "rhodium", 102.91, false},
        {46, "Pd", "palladium", 106.42, false},
        {47, "Ag", "silver", 107.87, false},
        {48, "Cd", "cadmium", 112.41, false},
        {49, "In", "indium", 114.82, false},
        {50, "Sn", "tin", 118.71, false},
        {51, "Sb", "antimony", 121.76, false},
        {52, "Te", "tellurium", 127.60, false},
        {53, "I", "iodine", 126.90, false},
        {54, "Xe", "xenon", 131.29, false},
        {55, "Cs", "caesium", 132.91, false},
        {56, "Ba", "barium", 137.33, false},
        {57, "La", "lanthanum", 138.91, false},
        {58, "Ce", "cerium", 140.12, false},
        {59, "Pr", "praseodymium", 140.91, false},
        {60, "Nd", "neodymium", 144.24, false},
        {61, "Pm", "promethium", 145.0, true},
        {62, "Sm", "samarium", 150.36, false},
        {63, "Eu", "europium", 151.96, false},
        {64, "Gd", "gadolinium", 157.25, false},
        {65, "Tb", "terbium", 158.93, false},
        {66, "Dy", "dysprosium", 162.50, false},
        {67, "Ho", "holmium", 164.93, false},
        {68, "Er", "erbium", 167.26, false},
        {69, "Tm", "thulium", 168.93, false},
        {70, "Yb", "ytterbium", 173.05, false},
        {71, "Lu", "lutetium", 174.97, false},
        {72, "Hf", "hafnium", 178.49, false},
        {73, "Ta", "tantalum", 180.95, false},
        {74, "W", "tungsten", 183.84, false},
        {75, "Re", "rhenium", 186.21, false},
        {76, "Os", "osmium", 190.23, false},
        {77, "Ir", "iridium", 192.22, false},
        {78, "Pt", "platinum", 195.08, false},
        {79, "Au", "gold", 196.97, false},
        {80, "Hg", "mercury", 200.59, false},
        {81, "Tl", "thallium", 204.38, false},
        {82, "Pb", "lead", 207.2, false},
        {83, "Bi", "bismuth", 208.98, false},
        {84, "Po", "polonium", 209.0, true},
        {85, "At", "astatine", 210.0, true},
        {86, "Rn", "radon", 222.0, true},
        {87, "Fr", "francium", 223.0, true},
        {88, "Ra", "radium", 226.0, true},
        {89, "Ac", "actinium", 227.0, true},
        {90, "Th", "thorium", 232.04, false},
        {91, "Pa", "protactinium", 231.04, false},
        {92, "U", "uranium", 238.03, false},
        {93, "Np", "neptunium", 237.0, true},
        {94, "Pu", "plutonium", 244.0, true},
        {95, "Am", "americium", 243.0, true},
        {96, "Cm", "curium", 247.0, true},
        {97, "Bk", "berkelium", 247.0, true},
        {98, "Cf", "californium", 251.0, true},
        {99, "Es", "einsteinium", 252.0, true},
        {100, "Fm", "fermium", 257.0, true},
        {101, "Md", "mendelevium", 258.0, true},
        {102, "No", "nobelium", 259.0, true},
        {103, "Lr", "lawrencium", 262.0, true},
        {104, "Rf", "rutherfordium", 267.0, true},
        {105, "Db", "dubnium", 268.0, true},
        {106, "Sg", "seaborgium", 269.0, true},
        {107, "Bh", "bohrium", 270.0, true},
        {108, "Hs", "hassium", 269.0, true},
        {109, "Mt", "meitnerium", 277.0, true},
        {110, "Ds", "darmstadtium", 281.0, true},
        {111, "Rg", "roentgenium", 282.0, true},
        {112, "Cn", "copernicium", 285.0, true},
        {113, "Nh", "nihonium", 285.0, true},
        {114, "Fl", "flerovium", 289.0, true},
        {115, "Mc", "moscovium", 288.0, true},
        {116, "Lv", "livermorium", 291.0, true},
        {117, "Ts", "tennessine", 294.0, true},
        {118, "Og", "oganesson", 294.0, true},
    }};
};

}    // namespace mathlib::physics
