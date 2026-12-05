import Lake
open Lake DSL

package «principia_lean» where
  leanOptions := #[
    ⟨`autoImplicit, false⟩
  ]

@[default_target]
lean_lib «Principia» where
  roots := #[`Principia]
