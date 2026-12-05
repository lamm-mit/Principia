/-
  Principia.Dim: Exact 6D SI Rational/Integer Dimensional Algebra
  Exponents represent [m, kg, s, K, A, mol] scaled by factor 2 (so half-integer exponents
  such as sqrt(E * rho) are exact integers without floating-point rounding).
-/

namespace Principia

structure Dim6 where
  m   : Int := 0
  kg  : Int := 0
  s   : Int := 0
  K   : Int := 0
  A   : Int := 0
  mol : Int := 0
  deriving DecidableEq, Repr, Inhabited

namespace Dim6

def dimensionless : Dim6 := ⟨0, 0, 0, 0, 0, 0⟩

-- Standard SI base & derived dimensions (scale = 2 per unit exponent)
def length       : Dim6 := ⟨2, 0, 0, 0, 0, 0⟩       -- m
def area         : Dim6 := ⟨4, 0, 0, 0, 0, 0⟩       -- m^2
def volume       : Dim6 := ⟨6, 0, 0, 0, 0, 0⟩       -- m^3
def mass         : Dim6 := ⟨0, 2, 0, 0, 0, 0⟩       -- kg
def time         : Dim6 := ⟨0, 0, 2, 0, 0, 0⟩       -- s
def frequency    : Dim6 := ⟨0, 0, -2, 0, 0, 0⟩      -- s^-1 (Hz)
def temperature  : Dim6 := ⟨0, 0, 0, 2, 0, 0⟩       -- K
def current      : Dim6 := ⟨0, 0, 0, 0, 2, 0⟩       -- A
def amount       : Dim6 := ⟨0, 0, 0, 0, 0, 2⟩       -- mol
def force        : Dim6 := ⟨2, 2, -4, 0, 0, 0⟩      -- N = kg·m·s^-2
def pressure     : Dim6 := ⟨-2, 2, -4, 0, 0, 0⟩     -- Pa = kg·m^-1·s^-2
def energy       : Dim6 := ⟨4, 2, -4, 0, 0, 0⟩      -- J = kg·m^2·s^-2
def power        : Dim6 := ⟨4, 2, -6, 0, 0, 0⟩      -- W = kg·m^2·s^-3
def irradiance   : Dim6 := ⟨0, 2, -6, 0, 0, 0⟩      -- W·m^-2 = kg·s^-3
def flexuralRig  : Dim6 := ⟨6, 2, -4, 0, 0, 0⟩      -- N·m^2 = kg·m^3·s^-2
def voltage      : Dim6 := ⟨4, 2, -6, 0, -2, 0⟩     -- V = kg·m^2·s^-3·A^-1
def resistance   : Dim6 := ⟨4, 2, -6, 0, -4, 0⟩     -- Ω = kg·m^2·s^-3·A^-2
def magField     : Dim6 := ⟨0, 2, -4, 0, -2, 0⟩     -- T = kg·s^-2·A^-1
def impedanceAc  : Dim6 := ⟨-4, 2, -2, 0, 0, 0⟩     -- Pa·s·m^-1 = kg·m^-2·s^-1

def mul (d1 d2 : Dim6) : Dim6 :=
  ⟨d1.m + d2.m, d1.kg + d2.kg, d1.s + d2.s, d1.K + d2.K, d1.A + d2.A, d1.mol + d2.mol⟩

def div (d1 d2 : Dim6) : Dim6 :=
  ⟨d1.m - d2.m, d1.kg - d2.kg, d1.s - d2.s, d1.K - d2.K, d1.A - d2.A, d1.mol - d2.mol⟩

def pow (d : Dim6) (k : Int) : Dim6 :=
  ⟨d.m * k, d.kg * k, d.s * k, d.K * k, d.A * k, d.mol * k⟩

def halfSqrt (d : Dim6) : Dim6 :=
  ⟨d.m / 2, d.kg / 2, d.s / 2, d.K / 2, d.A / 2, d.mol / 2⟩

def sameAdd (d1 d2 : Dim6) : Prop := d1 = d2

def isDimensionless (d : Dim6) : Prop := d = dimensionless

theorem mul_div_cancel (d1 d2 : Dim6) : div (mul d1 d2) d2 = d1 := by
  cases d1; cases d2
  simp [mul, div, Int.add_sub_cancel]

end Dim6
end Principia
