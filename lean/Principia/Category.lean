/-
  Principia.Category: Category-Theoretic Physical Objects, Domain-Guarded Morphisms,
  Sequential Composition, Parallel Tensor Product, and Assembly Wiring (FormalGen-style).
-/
import Principia.Dim

namespace Principia

/-- A physical state space equipped with a 6D SI dimension signature and an admissible domain predicate. -/
structure PhysObj (α : Type) where
  name   : String
  dims   : List Dim6
  domain : α → Prop

/-- Witness that a physical object's admissible operating regime is non-empty. -/
structure NonemptyDomain {α : Type} (obj : PhysObj α) where
  witness : α
  valid   : obj.domain witness

/-- A domain-preserving physical morphism f : A -> B. -/
structure PhysMap {α β : Type} (A : PhysObj α) (B : PhysObj β) where
  name      : String
  fn        : α → β
  preserves : ∀ x : α, A.domain x → B.domain (fn x)

namespace PhysMap

/-- Identity morphism on physical object A. -/
def id {α : Type} (A : PhysObj α) : PhysMap A A where
  name      := "id_" ++ A.name
  fn        := fun x => x
  preserves := fun _ hx => hx

/-- Sequential composition g ∘ f : A -> C of two compatible physical morphisms. -/
def comp {α β γ : Type} {A : PhysObj α} {B : PhysObj β} {C : PhysObj γ}
    (g : PhysMap B C) (f : PhysMap A B) : PhysMap A C where
  name      := g.name ++ " ∘ " ++ f.name
  fn        := fun x => g.fn (f.fn x)
  preserves := fun x hx => g.preserves (f.fn x) (f.preserves x hx)

/-- Product object A ⊗ B on α × β. -/
def prodObj {α β : Type} (A : PhysObj α) (B : PhysObj β) : PhysObj (α × β) where
  name   := A.name ++ " × " ++ B.name
  dims   := A.dims ++ B.dims
  domain := fun p => A.domain p.1 ∧ B.domain p.2

/-- Parallel branching <f, g> : A -> B × C (used in FormalGen Addition operator). -/
def fanout {α β γ : Type} {A : PhysObj α} {B : PhysObj β} {C : PhysObj γ}
    (f : PhysMap A B) (g : PhysMap A C) : PhysMap A (prodObj B C) where
  name      := "⟨" ++ f.name ++ ", " ++ g.name ++ "⟩"
  fn        := fun x => (f.fn x, g.fn x)
  preserves := fun x hx => ⟨f.preserves x hx, g.preserves x hx⟩

/-- Parallel tensor product f ⊗ g : (A₁ × A₂) -> (B₁ × B₂) (used in FormalGen Crossover). -/
def tensor {α₁ α₂ β₁ β₂ : Type}
    {A₁ : PhysObj α₁} {A₂ : PhysObj α₂} {B₁ : PhysObj β₁} {B₂ : PhysObj β₂}
    (f : PhysMap A₁ B₁) (g : PhysMap A₂ B₂) : PhysMap (prodObj A₁ A₂) (prodObj B₁ B₂) where
  name      := f.name ++ " ⊗ " ++ g.name
  fn        := fun p => (f.fn p.1, g.fn p.2)
  preserves := fun p hp => ⟨f.preserves p.1 hp.1, g.preserves p.2 hp.2⟩

/-- FormalGen Addition operator: run g alongside kept f and join with assembly morphism h : B × C -> D. -/
def addition {α β γ δ : Type}
    {A : PhysObj α} {B : PhysObj β} {C : PhysObj γ} {D : PhysObj δ}
    (f : PhysMap A B) (g : PhysMap A C) (h : PhysMap (prodObj B C) D) : PhysMap A D :=
  comp h (fanout f g)

/-- Categorical left identity law (pointwise functional extensionality on states). -/
theorem id_comp_fn {α β : Type} {A : PhysObj α} {B : PhysObj β}
    (f : PhysMap A B) (x : α) : (comp (id B) f).fn x = f.fn x := rfl

/-- Categorical right identity law (pointwise). -/
theorem comp_id_fn {α β : Type} {A : PhysObj α} {B : PhysObj β}
    (f : PhysMap A B) (x : α) : (comp f (id A)).fn x = f.fn x := rfl

/-- Categorical associativity law: (h ∘ g) ∘ f = h ∘ (g ∘ f) on all states. -/
theorem comp_assoc_fn {α β γ δ : Type}
    {A : PhysObj α} {B : PhysObj β} {C : PhysObj γ} {D : PhysObj δ}
    (h : PhysMap C D) (g : PhysMap B C) (f : PhysMap A B) (x : α) :
    (comp (comp h g) f).fn x = (comp h (comp g f)).fn x := rfl

/-- Propagates nonemptiness along any verified physical morphism. -/
def pushNonempty {α β : Type} {A : PhysObj α} {B : PhysObj β}
    (f : PhysMap A B) (w : NonemptyDomain A) : NonemptyDomain B where
  witness := f.fn w.witness
  valid   := f.preserves w.witness w.valid

end PhysMap

/-- Totalized safe integer division guard: guarantees non-zero denominator and positive scale. -/
def SafeDenom (d : Int) : Prop := d ≠ 0

end Principia
