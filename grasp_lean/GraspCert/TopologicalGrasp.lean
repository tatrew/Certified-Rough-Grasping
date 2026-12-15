import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Topology.Compactness.Compact
import Mathlib.Tactic

/-!
# TopologicalGrasp: Gale–Hex 2D Plane-Crossing & Non-Smooth Macro-Roughness Contact-Radius Existence

Autonomous port of the discrete dual-triangulation parity (Gale–Hex) and 2D plane-crossing
common-zero theorem (`plane_crossing_common_zero`) from:
> E. Salikhzyanov, *Similarity Rigidity, the Inverted 4D Picket-Fence, and Inscribed Squares
> on Non-Smooth Spirals* (`Similarity-Rigidity-Inscribed-Rectangles`:
> `square_rigidity/square_lean/SquareRigidity/SquareSpiralTheorem.lean`, Theorem 5.7(b)),

applied to **large-amplitude, non-smooth, non-monotone, non-Lipschitz macro-rough contact-radius
matching** (`η ~ O(1)`), where Banach's contraction mapping theorem (`4 C_L λ ≤ 1/2`) fails because
slopes or oscillations are uncontrolled:

1. **`plane_crossing_common_zero`**: Purely continuous 2D Poincaré–Miranda-type common-zero
   theorem on `[a, b] × [c, d]`, requiring **zero** differentiability, **zero** Lipschitz bound,
   and **zero** monotonicity (even Cantor-singular or Weierstrass-fractal functions!).
2. **`topological_2param_grasp_equilibrium`**: General 2-parameter continuous residual common-zero
   wrapper checking **only** unconditional boundary signs on `[a, b] × [c, d]`.
3. **`benchmark9_macro_wave_topological_grasp`**: Exact 2-parameter **contact-radius coincidence**
   `r₁(θ₁*) = r₂(θ₂*) = 1 + κ(θ₁*, θ₂*)` on the macro-rough polar profiles
   `r_k(θ) = 1 + (1/4) cos(8θ) + δ_k(θ)` for **ANY** continuous (possibly nowhere-differentiable)
   roughness `|δ_k(θ)| ≤ 1/20` (total roughness amplitude **`η = 3/10 = 0.30`**!) and **ANY**
   continuous opening/compliance coupling `|κ(θ₁, θ₂)| ≤ 1/10` (purely kinematic contact-radius
   existence; no surface normals or wrench closure asserted).
-/

namespace GraspCert

open Filter Topology

/-! #### Discrete Dual-Triangulation Parity (Gale-Hex Lemma) & 2D Plane-Crossing Common Zero -/

private inductive HexNode (n : ℕ) where
  | tri (i j : Fin n) (upper : Bool)
  | leftB (j : Fin n)
  | rightB (j : Fin n)
deriving DecidableEq

private def hexNodeEquiv (n : ℕ) :
    HexNode n ≃ ((Fin n × Fin n) × Bool) ⊕ (Fin n ⊕ Fin n) where
  toFun
    | .tri i j u => Sum.inl ((i, j), u)
    | .leftB j => Sum.inr (Sum.inl j)
    | .rightB j => Sum.inr (Sum.inr j)
  invFun
    | Sum.inl ((i, j), u) => .tri i j u
    | Sum.inr (Sum.inl j) => .leftB j
    | Sum.inr (Sum.inr j) => .rightB j
  left_inv x := by cases x <;> rfl
  right_inv x := by rcases x with ⟨⟨i, j⟩, u⟩ | j | j <;> rfl

@[instance_reducible] private def hexFintype (n : ℕ) : Fintype (HexNode n) :=
  Fintype.ofEquiv _ (hexNodeEquiv n).symm

/-- Oriented bipartite bichromatic dual edges on the `n × n` triangulated square grid. -/
private def hexEdge {n : ℕ} (col : ℕ → ℕ → Bool) : HexNode n → HexNode n → Prop
  | .leftB j, .tri i j' true => i.val = 0 ∧ j = j' ∧ col 0 j.val ≠ col 0 (j.val + 1)
  | .tri i j false, .rightB j' => i.val + 1 = n ∧ j = j' ∧ col n j.val ≠ col n (j.val + 1)
  | .tri i j false, .tri i' j' true =>
      (i = i' ∧ j = j' ∧ col i.val j.val ≠ col (i.val + 1) (j.val + 1)) ∨
      (i.val + 1 = i'.val ∧ j = j' ∧ col (i.val + 1) j.val ≠ col (i.val + 1) (j.val + 1)) ∨
      (i = i' ∧ j'.val + 1 = j.val ∧ col i.val j.val ≠ col (i.val + 1) j.val)
  | _, _ => False

private def hexAdj {n : ℕ} (col : ℕ → ℕ → Bool) (u v : HexNode n) : Prop :=
  hexEdge col u v ∨ hexEdge col v u

private lemma hexAdj_symm {n : ℕ} (col : ℕ → ℕ → Bool) {u v : HexNode n}
    (h : hexAdj col u v) : hexAdj col v u := h.symm

private lemma hexAdj_irrefl {n : ℕ} (col : ℕ → ℕ → Bool) (u : HexNode n) :
    ¬ hexAdj col u u := by
  cases u with
  | tri i j b => cases b <;> simp [hexAdj, hexEdge]
  | leftB j => simp [hexAdj, hexEdge]
  | rightB j => simp [hexAdj, hexEdge]

/-- Handshaking lemma on any finite subset `S`: for a symmetric irreflexive relation `adj`,
`∑ x ∈ S, #{y ∈ S | adj x y}` is even. -/
private lemma even_sum_adj_on {α : Type*} [DecidableEq α] (S : Finset α)
    (adj : α → α → Prop) [DecidableRel adj]
    (hsym : ∀ x y, adj x y → adj y x) (hirr : ∀ x, ¬ adj x x) :
    Even (∑ x ∈ S, (S.filter (adj x)).card) := by
  induction S using Finset.induction_on with
  | empty => simp
  | @insert a s ha ih =>
    rw [Finset.sum_insert ha]
    have h_a : ((insert a s).filter (adj a)).card = (s.filter (adj a)).card := by
      rw [Finset.filter_insert]; simp only [hirr a, ↓reduceIte]
    have h_s : ∑ x ∈ s, ((insert a s).filter (adj x)).card =
        ∑ x ∈ s, (s.filter (adj x)).card + (s.filter (adj a)).card := by
      have hterm : ∀ x ∈ s, ((insert a s).filter (adj x)).card =
          (s.filter (adj x)).card + if adj a x then 1 else 0 := by
        intro x _
        rw [Finset.filter_insert]
        by_cases hax : adj a x
        · simp only [hsym a x hax, hax, ↓reduceIte]
          exact Finset.card_insert_of_notMem (fun hm => ha (Finset.mem_filter.1 hm).1)
        · simp only [show ¬ adj x a from fun hxa => hax (hsym x a hxa), hax, ↓reduceIte, add_zero]
      rw [Finset.sum_congr rfl hterm, Finset.sum_add_distrib, Finset.sum_boole, Nat.cast_id]
    rw [h_a, h_s]
    obtain ⟨k, hk⟩ := ih
    exact ⟨k + (s.filter (adj a)).card, by omega⟩

private lemma odd_card_bichrom (b : ℕ → Bool) :
    ∀ m : ℕ, Odd ((Finset.range m).filter (fun j => b j ≠ b (j + 1))).card ↔ b 0 ≠ b m := by
  intro m; induction m with
  | zero => simp
  | succ m ih =>
    rw [Finset.range_add_one, Finset.filter_insert]
    by_cases hm : b m ≠ b (m + 1)
    · rw [ite_eq_left_iff.2 (fun h => absurd hm h), Finset.card_insert_of_notMem (by simp)]
      cases h0 : b 0 <;> cases h1 : b m <;> cases h2 : b (m + 1) <;> simp_all [Nat.odd_add]
    · rw [ite_eq_right_iff.2 (fun h => absurd h hm)]
      cases h0 : b 0 <;> cases h1 : b m <;> cases h2 : b (m + 1) <;> simp_all

/-- Explicit helper: the number of bichromatic edges of any 2-colored triangle is even (`0` or `2`). -/
private lemma even_bichrom_tri (b₁ b₂ b₃ : Bool) :
    Even ((if b₁ ≠ b₂ then 1 else 0) + (if b₂ ≠ b₃ then 1 else 0) + (if b₁ ≠ b₃ then 1 else 0)) := by
  cases b₁ <;> cases b₂ <;> cases b₃ <;> decide

private lemma card_filter_le_three_disj {α : Type*} [Fintype α] [DecidableEq α]
    (p : α → Prop) [DecidablePred p] (x₁ x₂ x₃ : Option α)
    (h12 : ∀ a, x₁ = some a → x₂ ≠ some a)
    (h13 : ∀ a, x₁ = some a → x₃ ≠ some a)
    (h23 : ∀ a, x₂ = some a → x₃ ≠ some a)
    (hiff : ∀ a, p a ↔ (x₁ = some a ∨ x₂ = some a ∨ x₃ = some a)) :
    (Finset.univ.filter p).card =
      (if x₁.isSome then 1 else 0) + (if x₂.isSome then 1 else 0) + (if x₃.isSome then 1 else 0) := by
  let s1 : Finset α := x₁.toFinset
  let s2 : Finset α := x₂.toFinset
  let s3 : Finset α := x₃.toFinset
  have heq : Finset.univ.filter p = s1 ∪ (s2 ∪ s3) := by
    ext a; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_union,
      Option.mem_toFinset, Option.mem_def, s1, s2, s3, hiff]
  have hd23 : Disjoint s2 s3 := Finset.disjoint_left.2 fun a ha2 ha3 =>
    h23 a (Option.mem_toFinset.1 ha2) (Option.mem_toFinset.1 ha3)
  have hd1 : Disjoint s1 (s2 ∪ s3) := Finset.disjoint_left.2 fun a ha1 ha23 => by
    rcases Finset.mem_union.1 ha23 with ha2 | ha3
    · exact h12 a (Option.mem_toFinset.1 ha1) (Option.mem_toFinset.1 ha2)
    · exact h13 a (Option.mem_toFinset.1 ha1) (Option.mem_toFinset.1 ha3)
  have hcard : ∀ o : Option α, o.toFinset.card = if o.isSome then 1 else 0 := fun o => by
    cases o <;> simp
  rw [heq, Finset.card_union_of_disjoint hd1, Finset.card_union_of_disjoint hd23,
    hcard x₁, hcard x₂, hcard x₃]
  omega

/-- **Gale-Hex Combinatorial Crossing Lemma**: on an `n × n` (`n ≥ 1`) triangulated grid colored
`false` along the bottom (`j = 0`) and `true` along the top (`j = n`), there exist `j_L, j_R : Fin n`
such that `leftB j_L` reaches `rightB j_R` through bichromatic dual edges `hexAdj col`. -/
private lemma hex_left_to_right_crossing {n : ℕ} (hn : 0 < n) (col : ℕ → ℕ → Bool)
    (hbot : ∀ i ≤ n, col i 0 = false)
    (htop : ∀ i ≤ n, col i n = true) :
    ∃ jL jR : Fin n, Relation.ReflTransGen (hexAdj col) (.leftB jL) (.rightB jR) := by
  classical
  let : Fintype (HexNode n) := hexFintype n
  by_contra hnone
  let reach (v : HexNode n) : Prop :=
    ∃ jL : Fin n, Relation.ReflTransGen (hexAdj col) (.leftB jL) v
  let S : Finset (HexNode n) := Finset.univ.filter reach
  have hS_closed : ∀ u ∈ S, ∀ v, hexAdj col u v → v ∈ S := by
    intro u hu v huv
    obtain ⟨jL, hpath⟩ := (Finset.mem_filter.1 hu).2
    exact Finset.mem_filter.2 ⟨Finset.mem_univ _, jL, hpath.tail huv⟩
  have hS_deg_eq : ∀ u ∈ S, (S.filter (hexAdj col u)).card =
      (Finset.univ.filter (hexAdj col u)).card := by
    intro u hu; congr 1; ext v
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    exact ⟨fun ⟨_, h⟩ => h, fun h => ⟨hS_closed u hu v h, h⟩⟩
  have hsum_even : Even (∑ u ∈ S, (Finset.univ.filter (hexAdj col u)).card) := by
    rw [← Finset.sum_congr rfl hS_deg_eq]
    exact even_sum_adj_on S (hexAdj col) (fun _ _ => hexAdj_symm col) (hexAdj_irrefl col)
  have hdeg_left : ∀ j : Fin n,
      (Finset.univ.filter (hexAdj col (.leftB j))).card =
        if col 0 j.val ≠ col 0 (j.val + 1) then 1 else 0 := by
    intro j
    by_cases hc : col 0 j.val ≠ col 0 (j.val + 1)
    · rw [ite_eq_left_iff.2 (fun h => absurd hc h)]
      have heq : Finset.univ.filter (hexAdj col (.leftB j)) = {.tri ⟨0, hn⟩ j true} := by
        ext v; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton]
        cases v with
        | leftB _ => simp [hexAdj, hexEdge]
        | rightB _ => simp [hexAdj, hexEdge]
        | tri i j' b =>
          cases b
          · simp [hexAdj, hexEdge]
          · simp [hexAdj, hexEdge, hc, Fin.ext_iff, eq_comm]
      rw [heq, Finset.card_singleton]
    · rw [ite_eq_right_iff.2 (fun h => absurd h hc)]
      have heq : Finset.univ.filter (hexAdj col (.leftB j)) = ∅ := by
        ext v; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty, iff_false]
        cases v with
        | leftB _ => simp [hexAdj, hexEdge]
        | rightB _ => simp [hexAdj, hexEdge]
        | tri i j' b => cases b <;> simp [hexAdj, hexEdge, hc]
      rw [heq, Finset.card_empty]
  have hdeg_tri_even : ∀ (i j : Fin n) (b : Bool),
      Even (Finset.univ.filter (hexAdj col (.tri i j b))).card := by
    intro i j b; cases b
    · -- Lower triangle `tri i j false`: vertices `(i, j), (i+1, j), (i+1, j+1)`
      let x1 : Option (HexNode n) :=
        if col i.val j.val ≠ col (i.val + 1) (j.val + 1) then some (.tri i j true) else none
      let x2 : Option (HexNode n) :=
        if h : col (i.val + 1) j.val ≠ col (i.val + 1) (j.val + 1) then
          if hi : i.val + 1 < n then some (.tri ⟨i.val + 1, hi⟩ j true) else some (.rightB j)
        else none
      let x3 : Option (HexNode n) :=
        if h : col i.val j.val ≠ col (i.val + 1) j.val then
          if hj : 0 < j.val then some (.tri i ⟨j.val - 1, by omega⟩ true) else none
        else none
      have hcard := card_filter_le_three_disj (hexAdj col (.tri i j false)) x1 x2 x3
        (fun a ha1 ha2 => by
          simp only [x1, x2] at ha1 ha2
          split_ifs at ha1 ha2 <;> simp at ha1 ha2
          all_goals (have h := ha1.trans ha2.symm; simp [Fin.ext_iff] at h))
        (fun a ha1 ha3 => by
          simp only [x1, x3] at ha1 ha3
          split_ifs at ha1 ha3; simp at ha1 ha3
          have h := ha1.trans ha3.symm; simp [Fin.ext_iff] at h; omega)
        (fun a ha2 ha3 => by
          simp only [x2, x3] at ha2 ha3
          split_ifs at ha2 ha3 <;> simp at ha2 ha3
          all_goals (have h := ha2.trans ha3.symm; simp [Fin.ext_iff] at h))
        (fun a => by
          cases a with
          | leftB j' =>
            simp only [hexAdj, hexEdge, or_false, false_iff, not_or, x1, x2, x3]
            refine ⟨?_, ?_, ?_⟩ <;> split_ifs <;> simp
          | rightB j' =>
            simp only [hexAdj, hexEdge, or_false, x1, x2, x3]
            constructor
            · rintro ⟨hi, rfl, hc⟩
              right; left
              have hc' : col (i.val + 1) j.val ≠ col (i.val + 1) (j.val + 1) := by simpa [hi] using hc
              simp [hc', show ¬ i.val + 1 < n by omega]
            · rintro (h | h | h)
              · split_ifs at h; simp at h
              · split_ifs at h with hc hi <;> simp at h
                have hieq : i.val + 1 = n := by omega
                exact ⟨hieq, h, by simpa [hieq] using hc⟩
              · split_ifs at h; simp at h
          | tri i' j' b' =>
            cases b'
            · simp only [hexAdj, hexEdge, or_false, false_iff, not_or, x1, x2, x3]
              refine ⟨?_, ?_, ?_⟩ <;> split_ifs <;> simp
            · simp only [hexAdj, hexEdge, or_false, x1, x2, x3]
              constructor
              · rintro (⟨rfl, rfl, hc⟩ | ⟨hi, rfl, hc⟩ | ⟨rfl, hj, hc⟩)
                · left; simp [hc]
                · right; left
                  have hc1 : col i'.val j.val ≠ col i'.val (j.val + 1) := by simpa [hi] using hc
                  simp [hi, hc1, i'.isLt]
                · right; right; simp [hc, show 0 < j.val by omega, Fin.ext_iff]; omega
              · rintro (h | h | h)
                · split_ifs at h with hc; simp at h
                  exact Or.inl ⟨h.1, h.2, hc⟩
                · split_ifs at h with hc hi <;> simp [Fin.ext_iff] at h
                  exact Or.inr (Or.inl ⟨h.1, Fin.ext h.2, hc⟩)
                · split_ifs at h with hc hj; simp [Fin.ext_iff] at h
                  exact Or.inr (Or.inr ⟨Fin.ext h.1, by omega, hc⟩))
      rw [hcard]
      have h1 : (if x1.isSome then 1 else 0) = if col i.val j.val ≠ col (i.val + 1) (j.val + 1) then 1 else 0 := by
        by_cases hc : col i.val j.val ≠ col (i.val + 1) (j.val + 1) <;> simp [x1, hc]
      have h2 : (if x2.isSome then 1 else 0) = if col (i.val + 1) j.val ≠ col (i.val + 1) (j.val + 1) then 1 else 0 := by
        by_cases hc : col (i.val + 1) j.val ≠ col (i.val + 1) (j.val + 1) <;>
          by_cases hi : i.val + 1 < n <;> simp [x2, hc, hi]
      have h3 : (if x3.isSome then 1 else 0) = if col i.val j.val ≠ col (i.val + 1) j.val then 1 else 0 := by
        by_cases hc : col i.val j.val ≠ col (i.val + 1) j.val
        · have hj : 0 < j.val := by
            by_contra hj0
            have hjeq : j.val = 0 := by omega
            rw [hjeq, hbot i.val (by omega), hbot (i.val + 1) (by omega)] at hc
            exact hc rfl
          simp [x3, hc, hj]
        · simp [x3, hc]
      rw [h1, h2, h3]
      have hev := even_bichrom_tri (col i.val j.val) (col (i.val + 1) j.val) (col (i.val + 1) (j.val + 1))
      convert hev using 1; omega
    · -- Upper triangle `tri i j true`: vertices `(i, j), (i, j+1), (i+1, j+1)`
      let x1 : Option (HexNode n) :=
        if col i.val j.val ≠ col (i.val + 1) (j.val + 1) then some (.tri i j false) else none
      let x2 : Option (HexNode n) :=
        if h : col i.val j.val ≠ col i.val (j.val + 1) then
          if hi : 0 < i.val then some (.tri ⟨i.val - 1, by omega⟩ j false) else some (.leftB j)
        else none
      let x3 : Option (HexNode n) :=
        if h : col i.val (j.val + 1) ≠ col (i.val + 1) (j.val + 1) then
          if hj : j.val + 1 < n then some (.tri i ⟨j.val + 1, hj⟩ false) else none
        else none
      have hcard := card_filter_le_three_disj (hexAdj col (.tri i j true)) x1 x2 x3
        (fun a ha1 ha2 => by
          simp only [x1, x2] at ha1 ha2
          split_ifs at ha1 ha2 <;> simp at ha1 ha2
          · have h := ha1.trans ha2.symm; simp [Fin.ext_iff] at h; omega
          · have h := ha1.trans ha2.symm; simp at h)
        (fun a ha1 ha3 => by
          simp only [x1, x3] at ha1 ha3
          split_ifs at ha1 ha3; simp at ha1 ha3
          have h := ha1.trans ha3.symm; simp [Fin.ext_iff] at h)
        (fun a ha2 ha3 => by
          simp only [x2, x3] at ha2 ha3
          split_ifs at ha2 ha3 <;> simp at ha2 ha3
          all_goals (have h := ha2.trans ha3.symm; simp [Fin.ext_iff] at h))
        (fun a => by
          cases a with
          | rightB j' =>
            simp only [hexAdj, hexEdge, false_or, false_iff, not_or, x1, x2, x3]
            refine ⟨?_, ?_, ?_⟩ <;> split_ifs <;> simp
          | leftB j' =>
            simp only [hexAdj, hexEdge, false_or, x1, x2, x3]
            constructor
            · rintro ⟨hi, rfl, hc⟩
              right; left
              have hc' : col i.val j'.val ≠ col i.val (j'.val + 1) := by simpa [hi] using hc
              simp [hc', show ¬ 0 < i.val by omega]
            · rintro (h | h | h)
              · split_ifs at h; simp at h
              · split_ifs at h with hc hi <;> simp at h
                have hi0 : i.val = 0 := by omega
                exact ⟨hi0, h.symm, by simpa [hi0, h] using hc⟩
              · split_ifs at h; simp at h
          | tri i' j' b' =>
            cases b'
            · simp only [hexAdj, hexEdge, false_or, x1, x2, x3]
              constructor
              · rintro (⟨rfl, rfl, hc⟩ | ⟨hi, rfl, hc⟩ | ⟨rfl, hj, hc⟩)
                · left; simp [hc]
                · right; left
                  have hc' : col i.val j'.val ≠ col i.val (j'.val + 1) := by simpa [hi] using hc
                  simp [hc', show 0 < i.val by omega, Fin.ext_iff]; omega
                · right; right
                  simp [hj, hc, j'.isLt]
              · rintro (h | h | h)
                · split_ifs at h with hc; simp at h
                  exact Or.inl ⟨h.1.symm, h.2.symm, by simpa [h.1, h.2] using hc⟩
                · split_ifs at h with hc hi <;> simp [Fin.ext_iff] at h
                  have hsub : i'.val + 1 = i.val := by omega
                  exact Or.inr (Or.inl ⟨hsub, (Fin.ext h.2).symm, by simpa [hsub, h.2] using hc⟩)
                · split_ifs at h with hc hj; simp [Fin.ext_iff] at h
                  exact Or.inr (Or.inr ⟨(Fin.ext h.1).symm, h.2, by simpa [h.1, h.2] using hc⟩)
            · simp only [hexAdj, hexEdge, false_or, false_iff, not_or, x1, x2, x3]
              refine ⟨?_, ?_, ?_⟩ <;> split_ifs <;> simp)
      rw [hcard]
      have h1 : (if x1.isSome then 1 else 0) = if col i.val j.val ≠ col (i.val + 1) (j.val + 1) then 1 else 0 := by
        by_cases hc : col i.val j.val ≠ col (i.val + 1) (j.val + 1) <;> simp [x1, hc]
      have h2 : (if x2.isSome then 1 else 0) = if col i.val j.val ≠ col i.val (j.val + 1) then 1 else 0 := by
        by_cases hc : col i.val j.val ≠ col i.val (j.val + 1) <;>
          by_cases hi : 0 < i.val <;> simp [x2, hc, hi]
      have h3 : (if x3.isSome then 1 else 0) = if col i.val (j.val + 1) ≠ col (i.val + 1) (j.val + 1) then 1 else 0 := by
        by_cases hc : col i.val (j.val + 1) ≠ col (i.val + 1) (j.val + 1)
        · have hj : j.val + 1 < n := by
            by_contra hjn
            have hjeq : j.val + 1 = n := by omega
            rw [hjeq, htop i.val (by omega), htop (i.val + 1) (by omega)] at hc
            exact hc rfl
          simp [x3, hc, hj]
        · simp [x3, hc]
      rw [h1, h2, h3]
      have hev := even_bichrom_tri (col i.val j.val) (col i.val (j.val + 1)) (col (i.val + 1) (j.val + 1))
      convert hev using 1; omega
  -- Split `S` into `leftB` nodes (all of which belong to `S`!) and `tri` nodes (no `rightB` in `S`):
  let SL : Finset (HexNode n) := Finset.univ.image HexNode.leftB
  have hSL_sub : SL ⊆ S := by
    intro u hu
    obtain ⟨j, _, rfl⟩ := Finset.mem_image.1 hu
    exact Finset.mem_filter.2 ⟨Finset.mem_univ _, j, Relation.ReflTransGen.refl⟩
  have hrest_even : Even (∑ u ∈ S \ SL, (Finset.univ.filter (hexAdj col u)).card) := by
    refine Finset.sum_induction _ Even (fun _ _ => Even.add) ⟨0, rfl⟩ fun u hu => ?_
    rw [Finset.mem_sdiff] at hu
    cases u with
    | tri i j b => exact hdeg_tri_even i j b
    | leftB j => exact absurd (Finset.mem_image.2 ⟨j, Finset.mem_univ _, rfl⟩) hu.2
    | rightB j =>
      obtain ⟨jL, hp⟩ := (Finset.mem_filter.1 hu.1).2
      exact absurd ⟨jL, j, hp⟩ hnone
  have hsplit := Finset.sum_sdiff hSL_sub (f := fun u => (Finset.univ.filter (hexAdj col u)).card)
  have hSL_even : Even (∑ u ∈ SL, (Finset.univ.filter (hexAdj col u)).card) := by
    obtain ⟨a, ha⟩ := hsum_even; obtain ⟨b, hb⟩ := hrest_even
    exact ⟨a - b, by omega⟩
  have hSL_eq : ∑ u ∈ SL, (Finset.univ.filter (hexAdj col u)).card =
      ((Finset.range n).filter (fun j => col 0 j ≠ col 0 (j + 1))).card := by
    rw [Finset.sum_image (fun _ _ _ _ h => by injection h)]
    simp_rw [hdeg_left, Finset.sum_boole, Nat.cast_id]
    refine Finset.card_bij (fun (j : Fin n) _ => j.val)
      (fun j hj => by
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_range] at hj ⊢
        exact ⟨j.isLt, hj⟩)
      (fun _ _ _ _ h => Fin.ext h)
      (fun k hk => by
        simp only [Finset.mem_filter, Finset.mem_range] at hk
        exact ⟨⟨k, hk.1⟩, Finset.mem_filter.2 ⟨Finset.mem_univ _, hk.2⟩, rfl⟩)
  have hodd : Odd ((Finset.range n).filter (fun j => col 0 j ≠ col 0 (j + 1))).card :=
    (odd_card_bichrom (col 0) n).2 (by rw [hbot 0 (by omega), htop 0 (by omega)]; decide)
  rw [hSL_eq] at hSL_even
  exact Nat.not_even_iff_odd.2 hodd hSL_even

private lemma discrete_ivt_reflTransGen {α : Type*} {adj : α → α → Prop} {g : α → ℝ}
    {u v : α} (hpath : Relation.ReflTransGen adj u v) (hu : 0 ≤ g u) (hv : g v < 0) :
    ∃ x y : α, adj x y ∧ 0 ≤ g x ∧ g y ≤ 0 := by
  induction hpath using Relation.ReflTransGen.head_induction_on with
  | refl => linarith
  | @head x y hxy _ ih =>
    by_cases hgy : 0 ≤ g y
    · exact ih hgy
    · exact ⟨x, y, hxy, hu, le_of_not_ge hgy⟩

/-- **Theorem 5.7(b) (2D Plane-Crossing Common-Zero Theorem, via Gale-Hex Parity + Compactness)**:
Let `f, g : ℝ × ℝ → ℝ` be continuous on the compact rectangle `K = [a, b] × [c, d]` (`a < b, c < d`).
Suppose `f < 0` on the bottom edge `y = c`, `f > 0` on the top edge `y = d`, `g > 0` at every zero
of `f` on the left edge `x = a`, and `g < 0` at every zero of `f` on the right edge `x = b`.
Then `f` and `g` share an exact common zero `(x*, y*) ∈ [a, b] × [c, d]`. -/
theorem plane_crossing_common_zero
    {a b c d : ℝ} (hab : a < b) (hcd : c < d)
    {f g : ℝ × ℝ → ℝ}
    (hf : ContinuousOn f (Set.Icc a b ×ˢ Set.Icc c d))
    (hg : ContinuousOn g (Set.Icc a b ×ˢ Set.Icc c d))
    (hbot : ∀ x ∈ Set.Icc a b, f (x, c) < 0)
    (htop : ∀ x ∈ Set.Icc a b, 0 < f (x, d))
    (hleft : ∀ y ∈ Set.Icc c d, f (a, y) = 0 → 0 < g (a, y))
    (hright : ∀ y ∈ Set.Icc c d, f (b, y) = 0 → g (b, y) < 0) :
    ∃ p ∈ Set.Icc a b ×ˢ Set.Icc c d, f p = 0 ∧ g p = 0 := by
  classical
  set K : Set (ℝ × ℝ) := Set.Icc a b ×ˢ Set.Icc c d
  set D : ℝ := max (b - a) (d - c)
  have hD_pos : 0 < D := lt_of_lt_of_le (sub_pos.2 hab) (le_max_left _ _)
  have happrox : ∀ m : ℕ, ∃ p p' q : ℝ × ℝ,
      p ∈ K ∧ p' ∈ K ∧ q ∈ K ∧
      0 ≤ f p ∧ f p' ≤ 0 ∧ 0 ≤ g p ∧ g q ≤ 0 ∧
      dist p p' ≤ D / ((m + 1 : ℕ) : ℝ) ∧
      dist p q ≤ 2 * D / ((m + 1 : ℕ) : ℝ) := by
    intro m
    set n : ℕ := m + 1
    have hn : 0 < n := Nat.succ_pos m
    have hnR : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.2 hn
    let gx : ℕ → ℝ := fun i => a + (i : ℝ) / (n : ℝ) * (b - a)
    let gy : ℕ → ℝ := fun j => c + (j : ℝ) / (n : ℝ) * (d - c)
    have hgx_mem : ∀ i ≤ n, gx i ∈ Set.Icc a b := fun i hi => by
      have hiR : (i : ℝ) ≤ (n : ℝ) := by exact_mod_cast hi
      have h0 : 0 ≤ (i : ℝ) / (n : ℝ) := by positivity
      have h1 : (i : ℝ) / (n : ℝ) ≤ 1 := (div_le_one hnR).2 hiR
      exact ⟨by dsimp [gx]; nlinarith, by dsimp [gx]; nlinarith⟩
    have hgy_mem : ∀ j ≤ n, gy j ∈ Set.Icc c d := fun j hj => by
      have hjR : (j : ℝ) ≤ (n : ℝ) := by exact_mod_cast hj
      have h0 : 0 ≤ (j : ℝ) / (n : ℝ) := by positivity
      have h1 : (j : ℝ) / (n : ℝ) ≤ 1 := (div_le_one hnR).2 hjR
      exact ⟨by dsimp [gy]; nlinarith, by dsimp [gy]; nlinarith⟩
    have hgx0 : gx 0 = a := by simp [gx]
    have hgxn : gx n = b := by simp [gx]
    have hgy0 : gy 0 = c := by simp [gy]
    have hgyn : gy n = d := by simp [gy]
    have hgx_step : ∀ i : ℕ, gx (i + 1) - gx i = (b - a) / (n : ℝ) := fun i => by
      simp only [gx]; push_cast; field_simp [ne_of_gt hnR]; ring
    have hgy_step : ∀ j : ℕ, gy (j + 1) - gy j = (d - c) / (n : ℝ) := fun j => by
      simp only [gy]; push_cast; field_simp [ne_of_gt hnR]; ring
    let col : ℕ → ℕ → Bool := fun i j => decide (0 ≤ f (gx i, gy j))
    have hcol_bot : ∀ i ≤ n, col i 0 = false := fun i hi => by
      simp only [col, hgy0, decide_eq_false_iff_not, not_le]
      exact hbot (gx i) (hgx_mem i hi)
    have hcol_top : ∀ i ≤ n, col i n = true := fun i hi => by
      simp only [col, hgyn, decide_eq_true_eq]
      exact le_of_lt (htop (gx i) (hgx_mem i hi))
    obtain ⟨jL, jR, hpath⟩ := hex_left_to_right_crossing hn col hcol_bot hcol_top
    -- Helper: 1D IVT on vertical boundary edge `x ∈ {a, b}` with sign change
    have hivt_edge : ∀ (x : ℝ), x ∈ Set.Icc a b → ∀ j : Fin n,
        (0 ≤ f (x, gy j.val)) ≠ (0 ≤ f (x, gy (j.val + 1))) →
        ∃ y ∈ Set.Icc (gy j.val) (gy (j.val + 1)), f (x, y) = 0 := by
      intro x hx j hdiff
      have hle : gy j.val ≤ gy (j.val + 1) := by
        have := hgy_step j.val; have : 0 < (d - c) / (n : ℝ) := div_pos (sub_pos.2 hcd) hnR; linarith
      have hsub : ∀ y ∈ Set.Icc (gy j.val) (gy (j.val + 1)), (x, y) ∈ K := fun y hy =>
        ⟨hx, (hgy_mem j.val (by omega)).1.trans hy.1, hy.2.trans (hgy_mem (j.val + 1) (by omega)).2⟩
      have hcont : ContinuousOn (fun y => f (x, y)) (Set.Icc (gy j.val) (gy (j.val + 1))) :=
        hf.comp (continuousOn_const.prodMk continuousOn_id) hsub
      by_cases h0 : 0 ≤ f (x, gy j.val)
      · have h1 : f (x, gy (j.val + 1)) < 0 := lt_of_not_ge fun h => hdiff (propext ⟨fun _ => h, fun _ => h0⟩)
        exact intermediate_value_Icc' hle hcont ⟨le_of_lt h1, h0⟩
      · have h1 : 0 ≤ f (x, gy (j.val + 1)) := by
          by_contra h1'; exact hdiff (propext ⟨fun h => absurd h h0, fun h => absurd h h1'⟩)
        exact intermediate_value_Icc hle hcont ⟨le_of_lt (lt_of_not_ge h0), h1⟩
    -- Assign box indices `(ix u, iy u)` and representative points `(P u, P' u)` inside each node's box:
    let nodeBox : HexNode n → Set (ℝ × ℝ)
      | .tri i j _ => Set.Icc (gx i.val) (gx (i.val + 1)) ×ˢ Set.Icc (gy j.val) (gy (j.val + 1))
      | .leftB j => {a} ×ˢ Set.Icc (gy j.val) (gy (j.val + 1))
      | .rightB j => {b} ×ˢ Set.Icc (gy j.val) (gy (j.val + 1))
    have hbox_sub : ∀ u, nodeBox u ⊆ K := by
      intro u p hp; cases u with
      | tri i j _ =>
        exact ⟨⟨(hgx_mem i.val (by omega)).1.trans hp.1.1, hp.1.2.trans (hgx_mem (i.val + 1) (by omega)).2⟩,
               ⟨(hgy_mem j.val (by omega)).1.trans hp.2.1, hp.2.2.trans (hgy_mem (j.val + 1) (by omega)).2⟩⟩
      | leftB j =>
        exact ⟨⟨le_of_eq hp.1.symm, (le_of_eq hp.1).trans (le_of_lt hab)⟩,
               ⟨(hgy_mem j.val (by omega)).1.trans hp.2.1, hp.2.2.trans (hgy_mem (j.val + 1) (by omega)).2⟩⟩
      | rightB j =>
        exact ⟨⟨(le_of_lt hab).trans (le_of_eq hp.1.symm), le_of_eq hp.1⟩,
               ⟨(hgy_mem j.val (by omega)).1.trans hp.2.1, hp.2.2.trans (hgy_mem (j.val + 1) (by omega)).2⟩⟩
    have hbox_diam : ∀ u, ∀ p ∈ nodeBox u, ∀ q ∈ nodeBox u, dist p q ≤ D / (n : ℝ) := by
      intro u p hp q hq
      rw [Prod.dist_eq, max_le_iff, Real.dist_eq, Real.dist_eq]
      have hba : (b - a) / (n : ℝ) ≤ D / (n : ℝ) :=
        div_le_div_of_nonneg_right (le_max_left _ _) (le_of_lt hnR)
      have hdc : (d - c) / (n : ℝ) ≤ D / (n : ℝ) :=
        div_le_div_of_nonneg_right (le_max_right _ _) (le_of_lt hnR)
      cases u with
      | tri i j _ =>
        have hx := hgx_step i.val; have hy := hgy_step j.val
        exact ⟨abs_le.2 ⟨by linarith [hp.1.1, hq.1.2], by linarith [hp.1.2, hq.1.1]⟩,
               abs_le.2 ⟨by linarith [hp.2.1, hq.2.2], by linarith [hp.2.2, hq.2.1]⟩⟩
      | leftB j =>
        have hy := hgy_step j.val; have hpe : p.1 = a := hp.1; have hqe : q.1 = a := hq.1
        exact ⟨by rw [hpe, hqe, sub_self, abs_zero]; positivity,
               abs_le.2 ⟨by linarith [hp.2.1, hq.2.2], by linarith [hp.2.2, hq.2.1]⟩⟩
      | rightB j =>
        have hy := hgy_step j.val; have hpe : p.1 = b := hp.1; have hqe : q.1 = b := hq.1
        exact ⟨by rw [hpe, hqe, sub_self, abs_zero]; positivity,
               abs_le.2 ⟨by linarith [hp.2.1, hq.2.2], by linarith [hp.2.2, hq.2.1]⟩⟩
    have hadj_dist : ∀ u v, hexAdj col u v →
        ∀ p ∈ nodeBox u, ∀ q ∈ nodeBox v, dist p q ≤ 2 * D / (n : ℝ) := by
      have hdir : ∀ u v, hexEdge col u v →
          ∀ p ∈ nodeBox u, ∀ q ∈ nodeBox v, dist p q ≤ 2 * D / (n : ℝ) := by
        intro u v huv p hp q hq
        rw [show 2 * D / (n : ℝ) = 2 * (D / (n : ℝ)) by ring,
            Prod.dist_eq, max_le_iff, Real.dist_eq, Real.dist_eq]
        have hD_nn : 0 ≤ D / (n : ℝ) := by positivity
        have hba : (b - a) / (n : ℝ) ≤ D / (n : ℝ) :=
          div_le_div_of_nonneg_right (le_max_left _ _) (le_of_lt hnR)
        have hdc : (d - c) / (n : ℝ) ≤ D / (n : ℝ) :=
          div_le_div_of_nonneg_right (le_max_right _ _) (le_of_lt hnR)
        cases u <;> cases v <;> simp [hexEdge] at huv
        · rename_i i j b1 i' j' b2
          cases b1 <;> cases b2 <;> simp at huv
          rcases huv with ⟨rfl, rfl, _⟩ | ⟨hi, rfl, _⟩ | ⟨rfl, hj, _⟩
          · have hx := hgx_step i.val; have hy := hgy_step j.val
            exact ⟨abs_le.2 ⟨by linarith [hp.1.1, hq.1.2], by linarith [hp.1.2, hq.1.1]⟩,
                   abs_le.2 ⟨by linarith [hp.2.1, hq.2.2], by linarith [hp.2.2, hq.2.1]⟩⟩
          · have hx1 := hgx_step i.val; have hx2 := hgx_step i'.val; have hy := hgy_step j.val
            have hxe : gx (i.val + 1) = gx i'.val := by rw [hi]
            exact ⟨abs_le.2 ⟨by linarith [hp.1.1, hq.1.2], by linarith [hp.1.2, hq.1.1]⟩,
                   abs_le.2 ⟨by linarith [hp.2.1, hq.2.2], by linarith [hp.2.2, hq.2.1]⟩⟩
          · have hx := hgx_step i.val; have hy1 := hgy_step j'.val; have hy2 := hgy_step j.val
            have hye : gy (j'.val + 1) = gy j.val := by rw [hj]
            exact ⟨abs_le.2 ⟨by linarith [hp.1.1, hq.1.2], by linarith [hp.1.2, hq.1.1]⟩,
                   abs_le.2 ⟨by linarith [hp.2.1, hq.2.2], by linarith [hp.2.2, hq.2.1]⟩⟩
        · rename_i i j b1 j'
          cases b1; swap; · simp at huv
          rcases huv with ⟨hi, rfl, _⟩
          have hx := hgx_step i.val; have hy := hgy_step j.val
          have hxe : gx (i.val + 1) = b := by rw [hi, hgxn]
          have hqe : q.1 = b := hq.1
          exact ⟨abs_le.2 ⟨by linarith [hp.1.1, hqe], by linarith [hp.1.2, hqe]⟩,
                 abs_le.2 ⟨by linarith [hp.2.1, hq.2.2], by linarith [hp.2.2, hq.2.1]⟩⟩
        · rename_i j i' j' b2
          cases b2; · simp at huv
          rcases huv with ⟨hi, rfl, _⟩
          have hx := hgx_step i'.val; have hy := hgy_step j.val
          have hxe : gx i'.val = a := by simpa [hi] using hgx0
          have hpe : p.1 = a := hp.1
          exact ⟨abs_le.2 ⟨by linarith [hpe, hq.1.2], by linarith [hpe, hq.1.1]⟩,
                 abs_le.2 ⟨by linarith [hp.2.1, hq.2.2], by linarith [hp.2.2, hq.2.1]⟩⟩
      intro u v huv p hp q hq
      rcases huv with h | h
      · exact hdir u v h p hp q hq
      · rw [dist_comm]; exact hdir v u h q hq p hp
    have hex_pair : ∀ u, (∃ v, hexAdj col u v) →
        ∃ p p' : ℝ × ℝ, p ∈ nodeBox u ∧ p' ∈ nodeBox u ∧ 0 ≤ f p ∧ f p' ≤ 0 ∧
          (∀ j, u = .leftB j → 0 < g p) ∧ (∀ j, u = .rightB j → g p < 0) := by
      have hfrom_bichrom : ∀ (u : HexNode n) (p₁ p₂ : ℝ × ℝ),
          p₁ ∈ nodeBox u → p₂ ∈ nodeBox u →
          (decide (0 ≤ f p₁) ≠ decide (0 ≤ f p₂)) →
          (∀ j, u ≠ .leftB j) → (∀ j, u ≠ .rightB j) →
          ∃ p p' : ℝ × ℝ, p ∈ nodeBox u ∧ p' ∈ nodeBox u ∧ 0 ≤ f p ∧ f p' ≤ 0 ∧
            (∀ j, u = .leftB j → 0 < g p) ∧ (∀ j, u = .rightB j → g p < 0) := by
        intro u p₁ p₂ h1 h2 hne hnl hnr
        by_cases hf1 : 0 ≤ f p₁
        · have hf2 : f p₂ < 0 := lt_of_not_ge fun h => hne (by simp [hf1, h])
          exact ⟨p₁, p₂, h1, h2, hf1, le_of_lt hf2, fun j e => absurd e (hnl j),
            fun j e => absurd e (hnr j)⟩
        · have hf2 : 0 ≤ f p₂ := by by_contra h; exact hne (by simp [hf1, h])
          exact ⟨p₂, p₁, h2, h1, hf2, le_of_lt (lt_of_not_ge hf1), fun j e => absurd e (hnl j),
            fun j e => absurd e (hnr j)⟩
      intro u ⟨v, huv⟩
      cases u with
      | leftB j =>
        have hc : col 0 j.val ≠ col 0 (j.val + 1) := by
          cases v with
          | tri i j' upper => cases upper <;> simp [hexAdj, hexEdge] at huv; exact huv.2.2
          | leftB _ => simp [hexAdj, hexEdge] at huv
          | rightB _ => simp [hexAdj, hexEdge] at huv
        have hdiff : (0 ≤ f (a, gy j.val)) ≠ (0 ≤ f (a, gy (j.val + 1))) := by
          intro e; apply hc; simp only [col, hgx0, e]
        obtain ⟨y, hy, hfy⟩ := hivt_edge a ⟨le_refl a, le_of_lt hab⟩ j hdiff
        have hyK : y ∈ Set.Icc c d :=
          ⟨(hgy_mem j.val (by omega)).1.trans hy.1, hy.2.trans (hgy_mem (j.val + 1) (by omega)).2⟩
        exact ⟨(a, y), (a, y), ⟨rfl, hy⟩, ⟨rfl, hy⟩, le_of_eq hfy.symm, le_of_eq hfy,
          (fun _ _ => hleft y hyK hfy), (fun _ e => nomatch e)⟩
      | rightB j =>
        have hc : col n j.val ≠ col n (j.val + 1) := by
          cases v with
          | tri i j' upper =>
            cases upper <;> simp [hexAdj, hexEdge] at huv
            rw [← huv.2.1]; exact huv.2.2
          | leftB _ => simp [hexAdj, hexEdge] at huv
          | rightB _ => simp [hexAdj, hexEdge] at huv
        have hdiff : (0 ≤ f (b, gy j.val)) ≠ (0 ≤ f (b, gy (j.val + 1))) := by
          intro e; apply hc; simp only [col, hgxn, e]
        obtain ⟨y, hy, hfy⟩ := hivt_edge b ⟨le_of_lt hab, le_refl b⟩ j hdiff
        have hyK : y ∈ Set.Icc c d :=
          ⟨(hgy_mem j.val (by omega)).1.trans hy.1, hy.2.trans (hgy_mem (j.val + 1) (by omega)).2⟩
        exact ⟨(b, y), (b, y), ⟨rfl, hy⟩, ⟨rfl, hy⟩, le_of_eq hfy.symm, le_of_eq hfy,
          (fun _ e => nomatch e), (fun _ _ => hright y hyK hfy)⟩
      | tri i j upper =>
        have hxle : gx i.val ≤ gx (i.val + 1) := by
          have := hgx_step i.val; have : 0 < (b - a) / (n : ℝ) := div_pos (sub_pos.2 hab) hnR; linarith
        have hyle : gy j.val ≤ gy (j.val + 1) := by
          have := hgy_step j.val; have : 0 < (d - c) / (n : ℝ) := div_pos (sub_pos.2 hcd) hnR; linarith
        have h00 : (gx i.val, gy j.val) ∈ nodeBox (.tri i j upper) := ⟨⟨le_refl _, hxle⟩, ⟨le_refl _, hyle⟩⟩
        have h10 : (gx (i.val + 1), gy j.val) ∈ nodeBox (.tri i j upper) := ⟨⟨hxle, le_refl _⟩, ⟨le_refl _, hyle⟩⟩
        have h01 : (gx i.val, gy (j.val + 1)) ∈ nodeBox (.tri i j upper) := ⟨⟨le_refl _, hxle⟩, ⟨hyle, le_refl _⟩⟩
        have h11 : (gx (i.val + 1), gy (j.val + 1)) ∈ nodeBox (.tri i j upper) := ⟨⟨hxle, le_refl _⟩, ⟨hyle, le_refl _⟩⟩
        have hnl : ∀ j₀, HexNode.tri i j upper ≠ .leftB j₀ := fun _ e => nomatch e
        have hnr : ∀ j₀, HexNode.tri i j upper ≠ .rightB j₀ := fun _ e => nomatch e
        cases upper
        · cases v with
          | leftB _ => simp [hexAdj, hexEdge] at huv
          | rightB j' =>
            simp only [hexAdj, hexEdge, or_false] at huv
            rcases huv with ⟨hi, rfl, hc⟩
            exact hfrom_bichrom (.tri i j false) (gx (i.val + 1), gy j.val) (gx (i.val + 1), gy (j.val + 1))
              h10 h11 (by simpa [col, hi] using hc) hnl hnr
          | tri i' j' b' =>
            cases b'; · simp [hexAdj, hexEdge] at huv
            simp only [hexAdj, hexEdge, or_false] at huv
            rcases huv with ⟨_, _, hc⟩ | ⟨_, _, hc⟩ | ⟨_, _, hc⟩
            · exact hfrom_bichrom (.tri i j false) _ _ h00 h11 hc hnl hnr
            · exact hfrom_bichrom (.tri i j false) _ _ h10 h11 hc hnl hnr
            · exact hfrom_bichrom (.tri i j false) _ _ h00 h10 hc hnl hnr
        · cases v with
          | rightB _ => simp [hexAdj, hexEdge] at huv
          | leftB j' =>
            simp only [hexAdj, hexEdge, false_or] at huv
            rcases huv with ⟨hi, rfl, hc⟩
            exact hfrom_bichrom (.tri i j' true) (gx i.val, gy j'.val) (gx i.val, gy (j'.val + 1))
              h00 h01 (by simpa [col, hi] using hc) hnl hnr
          | tri i' j' b' =>
            cases b'; swap; · simp [hexAdj, hexEdge] at huv
            simp only [hexAdj, hexEdge, false_or] at huv
            rcases huv with ⟨rfl, rfl, hc⟩ | ⟨hi, rfl, hc⟩ | ⟨rfl, hj, hc⟩
            · exact hfrom_bichrom (.tri i' j' true) _ _ h00 h11 hc hnl hnr
            · exact hfrom_bichrom (.tri i j' true) (gx i.val, gy j'.val) (gx i.val, gy (j'.val + 1))
                h00 h01 (by simpa [col, hi] using hc) hnl hnr
            · exact hfrom_bichrom (.tri i' j true) (gx i'.val, gy (j.val + 1)) (gx (i'.val + 1), gy (j.val + 1))
                h01 h11 (by simpa [col, hj] using hc) hnl hnr
    let P : HexNode n → ℝ × ℝ := fun u => if h : ∃ v, hexAdj col u v then (hex_pair u h).choose else (a, c)
    let P' : HexNode n → ℝ × ℝ := fun u => if h : ∃ v, hexAdj col u v then (hex_pair u h).choose_spec.choose else (a, c)
    have hP_spec : ∀ u, (∃ v, hexAdj col u v) →
        P u ∈ nodeBox u ∧ P' u ∈ nodeBox u ∧ 0 ≤ f (P u) ∧ f (P' u) ≤ 0 ∧
          (∀ j, u = .leftB j → 0 < g (P u)) ∧ (∀ j, u = .rightB j → g (P u) < 0) := by
      intro u hu; simp only [P, P', hu, ↓reduceDIte]
      exact (hex_pair u hu).choose_spec.choose_spec
    have hL_act : ∃ v, hexAdj col (.leftB jL) v := by
      rcases hpath.cases_head with h | ⟨v, hv, _⟩
      · exact absurd h (by simp)
      · exact ⟨v, hv⟩
    have hR_act : ∃ v, hexAdj col (.rightB jR) v := by
      rcases hpath.cases_tail with h | ⟨v, _, hv⟩
      · exact absurd h (by simp)
      · exact ⟨v, hexAdj_symm col hv⟩
    have hgL : 0 ≤ g (P (.leftB jL)) := le_of_lt ((hP_spec _ hL_act).2.2.2.2.1 jL rfl)
    have hgR : g (P (.rightB jR)) < 0 := (hP_spec _ hR_act).2.2.2.2.2 jR rfl
    obtain ⟨u, v, huv, hgu, hgv⟩ := discrete_ivt_reflTransGen (g := fun x => g (P x)) hpath hgL hgR
    have hsu := hP_spec u ⟨v, huv⟩
    have hsv := hP_spec v ⟨u, hexAdj_symm col huv⟩
    exact ⟨P u, P' u, P v, hbox_sub u hsu.1, hbox_sub u hsu.2.1, hbox_sub v hsv.1,
      hsu.2.2.1, hsu.2.2.2.1, hgu, hgv,
      hbox_diam u (P u) hsu.1 (P' u) hsu.2.1,
      hadj_dist u v huv (P u) hsu.1 (P v) hsv.1⟩
  let ps : ℕ → ℝ × ℝ := fun m => (happrox m).choose
  let ps' : ℕ → ℝ × ℝ := fun m => (happrox m).choose_spec.choose
  let qs : ℕ → ℝ × ℝ := fun m => (happrox m).choose_spec.choose_spec.choose
  have hsp : ∀ m, ps m ∈ K ∧ ps' m ∈ K ∧ qs m ∈ K ∧
      0 ≤ f (ps m) ∧ f (ps' m) ≤ 0 ∧ 0 ≤ g (ps m) ∧ g (qs m) ≤ 0 ∧
      dist (ps m) (ps' m) ≤ D / ((m + 1 : ℕ) : ℝ) ∧
      dist (ps m) (qs m) ≤ 2 * D / ((m + 1 : ℕ) : ℝ) :=
    fun m => (happrox m).choose_spec.choose_spec.choose_spec
  have hK_cpt : IsCompact K := isCompact_Icc.prod isCompact_Icc
  obtain ⟨p_star, hp_mem, φ, hφ_mono, hφ_lim⟩ := hK_cpt.tendsto_subseq (fun m => (hsp m).1)
  have hinv_zero : Tendsto (fun k : ℕ => (1 : ℝ) / ((φ k : ℝ) + 1)) atTop (𝓝 0) :=
    tendsto_one_div_add_atTop_nhds_zero_nat.comp hφ_mono.tendsto_atTop
  have hlim_p' : Tendsto (fun k => ps' (φ k)) atTop (𝓝 p_star) := by
    rw [Metric.tendsto_atTop]; intro ε hε
    obtain ⟨N₁, hN₁⟩ := (Metric.tendsto_atTop.1 hφ_lim) (ε / 2) (by linarith)
    obtain ⟨N₂, hN₂⟩ := (Metric.tendsto_atTop.1 (hinv_zero.const_mul D)) (ε / 2) (by linarith)
    refine ⟨max N₁ N₂, fun k hk => ?_⟩
    have h1 : dist (ps (φ k)) p_star < ε / 2 := hN₁ k ((le_max_left _ _).trans hk)
    have h2 := hN₂ k ((le_max_right _ _).trans hk)
    rw [Real.dist_eq, mul_zero, sub_zero, abs_of_nonneg (by positivity)] at h2
    have h3 : dist (ps' (φ k)) (ps (φ k)) ≤ D * (1 / ((φ k : ℝ) + 1)) := by
      rw [dist_comm]; convert (hsp (φ k)).2.2.2.2.2.2.2.1 using 1; push_cast; ring
    linarith [dist_triangle (ps' (φ k)) (ps (φ k)) p_star]
  have hlim_q : Tendsto (fun k => qs (φ k)) atTop (𝓝 p_star) := by
    rw [Metric.tendsto_atTop]; intro ε hε
    obtain ⟨N₁, hN₁⟩ := (Metric.tendsto_atTop.1 hφ_lim) (ε / 2) (by linarith)
    obtain ⟨N₂, hN₂⟩ := (Metric.tendsto_atTop.1 (hinv_zero.const_mul (2 * D))) (ε / 2) (by linarith)
    refine ⟨max N₁ N₂, fun k hk => ?_⟩
    have h1 : dist (ps (φ k)) p_star < ε / 2 := hN₁ k ((le_max_left _ _).trans hk)
    have h2 := hN₂ k ((le_max_right _ _).trans hk)
    rw [Real.dist_eq, mul_zero, sub_zero, abs_of_nonneg (by positivity)] at h2
    have h3 : dist (qs (φ k)) (ps (φ k)) ≤ (2 * D) * (1 / ((φ k : ℝ) + 1)) := by
      rw [dist_comm]; convert (hsp (φ k)).2.2.2.2.2.2.2.2 using 1; push_cast; ring
    linarith [dist_triangle (qs (φ k)) (ps (φ k)) p_star]
  have hf_ge : 0 ≤ f p_star :=
    ge_of_tendsto ((hf p_star hp_mem).tendsto.comp
      (tendsto_nhdsWithin_of_tendsto_nhds_of_eventually_within _ hφ_lim
        (Eventually.of_forall fun k => (hsp (φ k)).1)))
      (Eventually.of_forall fun k => (hsp (φ k)).2.2.2.1)
  have hf_le : f p_star ≤ 0 :=
    le_of_tendsto ((hf p_star hp_mem).tendsto.comp
      (tendsto_nhdsWithin_of_tendsto_nhds_of_eventually_within _ hlim_p'
        (Eventually.of_forall fun k => (hsp (φ k)).2.1)))
      (Eventually.of_forall fun k => (hsp (φ k)).2.2.2.2.1)
  have hg_ge : 0 ≤ g p_star :=
    ge_of_tendsto ((hg p_star hp_mem).tendsto.comp
      (tendsto_nhdsWithin_of_tendsto_nhds_of_eventually_within _ hφ_lim
        (Eventually.of_forall fun k => (hsp (φ k)).1)))
      (Eventually.of_forall fun k => (hsp (φ k)).2.2.2.2.2.1)
  have hg_le : g p_star ≤ 0 :=
    le_of_tendsto ((hg p_star hp_mem).tendsto.comp
      (tendsto_nhdsWithin_of_tendsto_nhds_of_eventually_within _ hlim_q
        (Eventually.of_forall fun k => (hsp (φ k)).2.2.1)))
      (Eventually.of_forall fun k => (hsp (φ k)).2.2.2.2.2.2.1)
  exact ⟨p_star, hp_mem, le_antisymm hf_le hf_ge, le_antisymm hg_le hg_ge⟩


/-! ### Topological Macro-Rough Grasping Theorems (Zero Smoothness, Zero Small-`η` Requirement) -/

/-- **Theorem 8.1 (2-Parameter Continuous Non-Smooth Grasp Equilibrium Certificate)**:
Given ANY two continuous residual functions `F₁, F₂ : ℝ × ℝ → ℝ` (for example, coupled jaw
opening differences, or net force/torque balance of a symmetric 2-pair 4-finger gripper) on a
parameter box `[a, b] × [c, d]` satisfying boundary sign reversal (`F₁ < 0` bottom, `F₁ > 0` top,
`F₂ > 0` left, `F₂ < 0` right), there exists an **exact** equilibrium `(x*, y*) ∈ [a, b] × [c, d]`
with `F₁(x*, y*) = 0` and `F₂(x*, y*) = 0` — requiring **zero** derivatives and **zero** Lipschitz
bounds (arbitrarily large, non-monotone, or fractal roughness allowed inside the box!). -/
theorem topological_2param_grasp_equilibrium
    {a b c d : ℝ} (hab : a < b) (hcd : c < d)
    {F₁ F₂ : ℝ × ℝ → ℝ}
    (hF₁ : ContinuousOn F₁ (Set.Icc a b ×ˢ Set.Icc c d))
    (hF₂ : ContinuousOn F₂ (Set.Icc a b ×ˢ Set.Icc c d))
    (hbot : ∀ x ∈ Set.Icc a b, F₁ (x, c) < 0)
    (htop : ∀ x ∈ Set.Icc a b, 0 < F₁ (x, d))
    (hleft : ∀ y ∈ Set.Icc c d, 0 < F₂ (a, y))
    (hright : ∀ y ∈ Set.Icc c d, F₂ (b, y) < 0) :
    ∃ p ∈ Set.Icc a b ×ˢ Set.Icc c d, F₁ p = 0 ∧ F₂ p = 0 :=
  plane_crossing_common_zero hab hcd hF₁ hF₂ hbot htop
    (fun y hy _ => hleft y hy) (fun y hy _ => hright y hy)

/-- **Benchmark 9 (Macro-Wave Non-Smooth Contact-Radius Coincidence — `η_total = 3/10 = 0.30`!)**:
Consider two polar macro-wave jaw profiles
`r₁(θ) = 1 + (1/4) cos(8θ) + δ₁(θ)` and `r₂(θ) = 1 + (1/4) cos(8θ) + δ₂(θ)`
where `δ₁, δ₂ : ℝ → ℝ` are **ARBITRARY continuous** (possibly nowhere-differentiable Weierstrass
or Cantor-singular!) perturbations with `|δ_k(θ)| ≤ 1/20` (total peak-to-nominal amplitude
`η = 1/4 + 1/20 = 3/10 = 0.30`), and `κ : ℝ × ℝ → ℝ` is **ANY** continuous opening-coupling
function with `|κ(θ₁, θ₂)| ≤ 1/10`.

Then there exists `(θ₁*, θ₂*) ∈ [0, π/8] × [π/2, 5π/8]` solving BOTH coupled geometric equations
simultaneously (a kinematic Poincaré–Miranda contact-radius coincidence, without force/torque
closure or `Q₁`):
1. `r₁(θ₁*) = r₂(θ₂*)` (equal jaw opening), and
2. `r₂(θ₂*) = 1 + κ(θ₁*, θ₂*)` (coupled radius target),
with strictly positive radius `r₁(θ₁*) ∈ [9/10, 11/10]`. -/
theorem benchmark9_macro_wave_topological_grasp
    (δ₁ δ₂ : ℝ → ℝ) (κ : ℝ × ℝ → ℝ)
    (hδ₁_cont : Continuous δ₁) (hδ₂_cont : Continuous δ₂) (hκ_cont : Continuous κ)
    (hδ₁ : ∀ θ, |δ₁ θ| ≤ 1 / 20)
    (hδ₂ : ∀ θ, |δ₂ θ| ≤ 1 / 20)
    (hκ : ∀ p, |κ p| ≤ 1 / 10) :
    let r₁ : ℝ → ℝ := fun θ => 1 + (1 / 4) * Real.cos (8 * θ) + δ₁ θ
    let r₂ : ℝ → ℝ := fun θ => 1 + (1 / 4) * Real.cos (8 * θ) + δ₂ θ
    ∃ θ₁ ∈ Set.Icc (0 : ℝ) (Real.pi / 8),
    ∃ θ₂ ∈ Set.Icc (Real.pi / 2) (5 * Real.pi / 8),
      r₁ θ₁ = r₂ θ₂ ∧
      r₂ θ₂ = 1 + κ (θ₁, θ₂) ∧
      9 / 10 ≤ r₁ θ₁ ∧ r₁ θ₁ ≤ 11 / 10 := by
  intro r₁ r₂
  let F₁ : ℝ × ℝ → ℝ := fun p => (1 + κ p) - r₂ p.2
  let F₂ : ℝ × ℝ → ℝ := fun p => r₁ p.1 - r₂ p.2
  have hr₁_cont : Continuous r₁ := by
    change Continuous (fun θ => 1 + (1 / 4) * Real.cos (8 * θ) + δ₁ θ)
    fun_prop
  have hr₂_cont : Continuous r₂ := by
    change Continuous (fun θ => 1 + (1 / 4) * Real.cos (8 * θ) + δ₂ θ)
    fun_prop
  have hF₁_cont : Continuous F₁ := (continuous_const.add hκ_cont).sub (hr₂_cont.comp continuous_snd)
  have hF₂_cont : Continuous F₂ := (hr₁_cont.comp continuous_fst).sub (hr₂_cont.comp continuous_snd)
  have hpi : 0 < Real.pi := Real.pi_pos
  have hcos_0 : Real.cos (8 * 0) = 1 := by simp
  have hcos_pi8 : Real.cos (8 * (Real.pi / 8)) = -1 := by
    rw [show 8 * (Real.pi / 8) = Real.pi by ring, Real.cos_pi]
  have hcos_pi2 : Real.cos (8 * (Real.pi / 2)) = 1 := by
    rw [show 8 * (Real.pi / 2) = 2 * (2 * Real.pi) by ring,
        show (2 : ℝ) * (2 * Real.pi) = ((2 : ℕ) : ℝ) * (2 * Real.pi) by norm_num,
        Real.cos_nat_mul_two_pi]
  have hcos_5pi8 : Real.cos (8 * (5 * Real.pi / 8)) = -1 := by
    rw [show 8 * (5 * Real.pi / 8) = Real.pi + 2 * (2 * Real.pi) by ring,
        show Real.pi + 2 * (2 * Real.pi) = Real.pi + ((2 : ℕ) : ℝ) * (2 * Real.pi) by norm_num,
        Real.cos_add_nat_mul_two_pi, Real.cos_pi]
  obtain ⟨⟨θ₁, θ₂⟩, ⟨hθ₁, hθ₂⟩, h1, h2⟩ := plane_crossing_common_zero
    (a := 0) (b := Real.pi / 8) (c := Real.pi / 2) (d := 5 * Real.pi / 8)
    (by linarith) (by linarith)
    hF₁_cont.continuousOn hF₂_cont.continuousOn
    (fun x _ => by
      dsimp only [F₁, r₂]
      rw [hcos_pi2]
      linarith [(abs_le.1 (hκ (x, Real.pi / 2))).2, (abs_le.1 (hδ₂ (Real.pi / 2))).1])
    (fun x _ => by
      dsimp only [F₁, r₂]
      rw [hcos_5pi8]
      linarith [(abs_le.1 (hκ (x, 5 * Real.pi / 8))).1, (abs_le.1 (hδ₂ (5 * Real.pi / 8))).2])
    (fun y _ hf0 => by
      dsimp only [F₁, F₂, r₁, r₂] at hf0 ⊢
      rw [hcos_0]
      linarith [(abs_le.1 (hκ (0, y))).2, (abs_le.1 (hδ₁ 0)).1])
    (fun y _ hf0 => by
      dsimp only [F₁, F₂, r₁, r₂] at hf0 ⊢
      rw [hcos_pi8]
      linarith [(abs_le.1 (hκ (Real.pi / 8, y))).1, (abs_le.1 (hδ₁ (Real.pi / 8))).2])
  have heq1 : r₂ θ₂ = 1 + κ (θ₁, θ₂) := by dsimp only [F₁] at h1; linarith
  have heq2 : r₁ θ₁ = r₂ θ₂ := by dsimp only [F₂] at h2; linarith
  have hk := abs_le.1 (hκ (θ₁, θ₂))
  exact ⟨θ₁, hθ₁, θ₂, hθ₂, heq2, heq1, by linarith, by linarith⟩

end GraspCert
