import GraspCert

/-!
# `grasp_cert_cli`: Executable Exact-Rational Grasp Certificate Verifier

Runs the formally verified computable checkers from `GraspCert` (all 18 exact-rational checkers
across `GraspBenchmarks.lean` and `RationalVerifiers.lean`: `verifyFormClosureICR`,
`verifyPosNormalICR2D/3D`, `verifyRoughICR2D/3D`, `verifyCoulombICR2D/3D`,
`verifyRoughCoulombICR2D/3D`, `verifyKinematicPicket`, `verifyJointKinematicFormClosure`,
`verifyJointKinematicCoulomb`, `verifyComponentwiseICR`, `verifyFlatRoughICR2D`,
`verifyMesoRoughCoulombICR2D/3D`, `verifyQuadCage2D`, and `verifyRegTetraCage3D`) on the 24
built-in benchmark certificates (`--self-test`), or checks an external wrench-space ICR
certificate file (`--check <path>`, dispatching `verifyFormClosureICR` in `icr <d>` format).

External file format (whitespace-separated tokens, `#` comments ignored):
```
icr <d>
<C0> <lam_min> <eps>
<w0_{0,0}> ... <w0_{0,d-1}>
...
<w0_{d,0}> ... <w0_{d,d-1}>
<B0_{0,0}> ... <B0_{0,d}>
...
<B0_{d,0}> ... <B0_{d,d}>
```
where every scalar is an integer `k` or exact fraction `p/q` (`q ≠ 0`).
-/

open GraspCert

private def trimStr (s : String) : String :=
  let cs := s.toList.dropWhile Char.isWhitespace
  String.ofList (cs.reverse.dropWhile Char.isWhitespace).reverse

private def splitTokens (s : String) : List String :=
  let rec go (cur : List Char) (acc : List String) : List Char → List String
    | [] =>
      let acc' := if cur.isEmpty then acc else String.ofList cur.reverse :: acc
      acc'.reverse
    | c :: rest =>
      if c.isWhitespace || c == ',' then
        let acc' := if cur.isEmpty then acc else String.ofList cur.reverse :: acc
        go [] acc' rest
      else
        go (c :: cur) acc rest
  go [] [] s.toList

private def parseRat (s : String) : Option ℚ :=
  let t := trimStr s
  match t.splitOn "/" with
  | [a] => (trimStr a).toInt?.map fun n => (n : ℚ)
  | [a, b] =>
    match (trimStr a).toInt?, (trimStr b).toInt? with
    | some n, some d => if d == 0 then none else some ((n : ℚ) / (d : ℚ))
    | _, _ => none
  | _ => none

private def stripComments (txt : String) : List String :=
  txt.splitOn "\n"
    |>.map (fun line => (line.splitOn "#").headD "")
    |>.flatMap splitTokens
    |>.filter (fun tok => !tok.isEmpty)

private def parseRatArray (toks : List String) : Option (Array ℚ) :=
  toks.foldlM (fun acc tok => do
    let q ← parseRat tok
    pure (acc.push q)) #[]

private def runSelfTest : IO UInt32 := do
  let checks : List (String × Bool) := [
    ("BM1 2D form-closure ICR (ε = 1/100)",
      verifyFormClosureICR (fun j => wrench2DQ (bm1_p0Q j) (bm1_n0Q j))
        bm1_B0Q (5 / 4) (1 / 4) (1 / 100)),
    ("BM1 2D Super-Weierstrass rough finite-tip ICR (R_tip=1/2, η=1/350000)",
      verifyRoughICR2D bm1_p0Q bm1_n0Q bm1_B0Q
        (6 / 5) (5 / 4) (1 / 4) (1 / 2) 1 (1 / 350000) (1 / 2000000) (1 / 1000)
        (62 / 10000) (73 / 10000)),
    ("BM3a 3D 7-finger form-closure ICR (ε = 1/1344)",
      verifyFormClosureICR (fun j => wrench3DQ (bm3_p0Q j) (bm3_n0Q j))
        bm3_B0Q 2 (1 / 12) (1 / 1344)),
    ("BM3a 3D 7-finger pos+normal ICR (δ_p=1/5000, δ_n=1/2500)",
      verifyPosNormalICR3D bm3_p0Q bm3_n0Q bm3_B0Q
        (13 / 10) 2 (1 / 12) (1 / 5000) (1 / 2500)),
    ("BM3b 3D 7-finger rough finite-tip ICR (R_tip=1/2, η=1e-8)",
      verifyRoughICR3D bm3_p0Q bm3_n0Q bm3_B0Q
        (13 / 10) 2 (1 / 12) (1 / 2) 1 (1 / 100000000) (1 / 800000000) (1 / 20000)
        (36 / 100000) (42 / 100000)),
    ("BM4a 2D 3-finger Coulomb force-closure ICR (μ ≥ 1/2)",
      verifyCoulombICR2D bm4a_p0Q bm4a_n0Q bm4a_idx bm4a_sQ bm4a_B0Q
        (3 / 2) (13 / 8) (3 / 16) (1 / 2) (1 / 1000) (1 / 1000)),
    ("BM4b 3D 4-finger Coulomb force-closure ICR (μ ≥ 1/2)",
      verifyCoulombICR3D bm4b_p0Q bm4b_n0Q bm4b_idx bm4b_tQ bm4b_B0Q
        1 (13 / 4) (5 / 72) (1 / 2) (1 / 20000) (1 / 20000)),
    ("BM4b-rough 3D 4-finger rough finite-tip Coulomb ICR (R_tip=1/2, η=1e-10)",
      verifyRoughCoulombICR3D bm4b_p0Q bm4b_n0Q bm4b_idx bm4b_tQ bm4b_B0Q
        1 (13 / 4) (5 / 72) (1 / 2) (1 / 2) 1 (1 / 10000000000) (1 / 80000000000)
        (1 / 200000) (36 / 1000000) (42 / 1000000)),
    ("BM5a Boss #1 4-jaw kinematic picket-fence (det L₀ = -64)",
      verifyKinematicPicket unitSquareQQ bm5a_uQ bm5a_BLQ
        (499 / 64) (1 / 100000) (1 / 200000000) (1 / 100)),
    ("BM5a Boss #1 4-jaw form-closure ICR (Q₁ ≥ 1/1252)",
      verifyPosNormalICR2D unitSquareQQ bm5a_n0Q bm5a_BWQ
        1 (313 / 20) (1 / 20) (1 / 200000) (1 / 200000)),
    ("BM5a Boss #1 4-jaw JOINT kinematic + drift + form-closure",
      verifyJointKinematicFormClosure unitSquareQQ bm5a_uQ bm5a_n0Q bm5a_BLQ bm5a_BWQ
        1 8 (499 / 64) (1 / 100000) (1 / 200000000) (1 / 100) (313 / 20) (1 / 20)
        (1 / 200000) (1 / 200000)),
    ("BM5b (3,4,5) Pythagorean 4-jaw kinematic picket-fence (det L₀ = -64/9)",
      verifyKinematicPicket unitSquareQQ bm5b_uQ bm5b_BLQ
        (147 / 64) (1 / 1000) (1 / 100000) (1 / 100)),
    ("BM5b (3,4,5) Pythagorean 4-jaw form-closure ICR (Q₁ ≥ 9/1076)",
      verifyPosNormalICR2D unitSquareQQ bm5b_n0Q bm5b_BWQ
        1 (269 / 144) (1 / 16) (1 / 2000) (1 / 2000)),
    ("BM5b (3,4,5) Pythagorean 4-jaw JOINT kinematic + drift + form-closure",
      verifyJointKinematicFormClosure unitSquareQQ bm5b_uQ bm5b_n0Q bm5b_BLQ bm5b_BWQ
        1 (4 / 3) (147 / 64) (1 / 1000) (1 / 100000) (1 / 100) (269 / 144) (1 / 16)
        (1 / 2000) (1 / 2000)),
    ("BM5c (3,4,5) Pythagorean 4-jaw JOINT kinematic + Coulomb (μ ≥ 1/2, Q₁ ≥ 7/180)",
      verifyJointKinematicCoulomb unitSquareQQ bm5b_uQ bm5b_n0Q bm5c_idx bm5c_sQ bm5b_BLQ bm5c_BWQ
        1 (4 / 3) (147 / 64) (1 / 1000) (1 / 20000) (1 / 100) (135 / 112) (3 / 16) (1 / 2)
        (1 / 400) (1 / 400)),
    ("BM6a 3D 4-finger meso-rough Coulomb (μ ≥ 1 → 1/2, R_tip=1/2, η=1/80)",
      verifyMesoRoughCoulombICR3D bm4b_p0Q bm4b_n0Q bm4b_idx bm4b_tQ bm4b_B0Q
        (13 / 4) (1 / 4) (3 / 100) (1 / 40) 1 (1 / 2) (1 / 2) (1 / 80) (19 / 60) (1 / 100)),
    ("BM6b-flat 2D 4-finger frictionless flat-filter (μ=0, R_tip=1/2, η=1/5000)",
      verifyFlatRoughICR2D bm1_p0Q bm1_n0Q bm1_B0Q
        (6 / 5) (5 / 4) (1 / 4) (3 / 50) (17 / 100) (1 / 2) (1 / 5000) (1 / 100) (1 / 25)),
    ("BM6b-coulomb 2D 4-finger meso-rough Coulomb (μ ≥ 1 → 1/2, R_tip=1/2, η=1/80)",
      verifyMesoRoughCoulombICR2D bm1_p0Q bm1_n0Q bm6b_coul_idx bm6b_coul_sQ bm1_B0Q
        (5 / 4) (3 / 10) (3 / 40) (1 / 8) 1 (1 / 2) (1 / 2) (1 / 80) (19 / 60) (1 / 10)),
    ("BM7 2D 4-finger frictionless V-groove interlocking (μ=0, η=3/20, Q₁ ≥ 1/8)",
      verifyComponentwiseICR (fun j => wrench2DQ (bm7_flank_pQ j) (bm7_flank_nQ j))
        bm7_B0Q (fun _ _ => 0) 2 0 0 (1 / 4)),
    ("BM8a 2D 4-finger sandwich caging (BM1 square, μ=0, η=1/20)",
      verifyQuadCage2D (31 / 20) (1 / 2) (1 / 2) (19 / 20)),
    ("BM8b 2D 4-finger balanced sandwich caging (s=1/5, μ=0, η=1/6)",
      verifyQuadCage2D (5 / 3) (1 / 5) (1 / 2) (5 / 6)),
    ("BM8b-sym 2D 4-finger symmetric sandwich caging (s=0, μ=0, η=1/4)",
      verifyQuadCage2D (7 / 4) 0 (1 / 2) (3 / 4)),
    ("BM8c 3D 4-sphere tetrahedral sandwich caging (R_tip=1, μ=0, η=1/20)",
      verifyRegTetraCage3D ((41 / 20) ^ 2) 1 (19 / 20)),
    ("BM8c-wide 3D 4-sphere tetrahedral sandwich caging (R_tip=2, μ=0, η=1/12)",
      verifyRegTetraCage3D ((37 / 12) ^ 2) 2 (11 / 12))
  ]
  let mut allOk := true
  for (label, ok) in checks do
    IO.println s!"[{if ok then "PASS" else "FAIL"}] {label}"
    if !ok then allOk := false
  if allOk then
    IO.println s!"All {checks.length}/{checks.length} exact rational certificates PASSED."
    return 0
  else
    IO.eprintln "ERROR: One or more certificates FAILED."
    return 1

private def checkExternalICR (path : String) : IO UInt32 := do
  let txt ← IO.FS.readFile path
  let toks := stripComments txt
  match toks with
  | "icr" :: dStr :: rest =>
    match dStr.toNat? with
    | none =>
      IO.eprintln s!"Invalid dimension: {dStr}"
      return 2
    | some d =>
      let n := d + 1
      let expected := 3 + n * d + n * n
      if rest.length != expected then
        IO.eprintln s!"Expected {expected} rational values for d={d}, got {rest.length}"
        return 2
      match parseRatArray rest with
      | none =>
        IO.eprintln "Failed to parse rational token in certificate file."
        return 2
      | some arr =>
        let C₀ := arr[0]!
        let lam_min := arr[1]!
        let ε := arr[2]!
        let w₀ : Fin n → Fin d → ℚ := fun j i => arr[3 + j.1 * d + i.1]!
        let B₀ : Matrix (Fin n) (Fin n) ℚ := fun i j => arr[3 + n * d + i.1 * n + j.1]!
        let ok := verifyFormClosureICR w₀ B₀ C₀ lam_min ε
        if ok then
          IO.println s!"VALID (d={d}, Q1 >= {lam_min / (4 * C₀)}, eps = {ε})"
          return 0
        else
          IO.println s!"INVALID (d={d})"
          return 1
  | _ =>
    IO.eprintln "Expected header: icr <d>"
    return 2

def main (args : List String) : IO UInt32 := do
  match args with
  | [] | ["--self-test"] => runSelfTest
  | ["--check", path] => checkExternalICR path
  | _ =>
    IO.println "Usage: grasp_cert_cli [--self-test | --check <cert_file>]"
    return 2
