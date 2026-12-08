# Correction note for the version 1.1 release of the acceptance audit code

## What was wrong in version 1 (tag acceptance-audit-freeze-v1)

Each betting test keeps the null budget left for the images not yet drawn:

K = p·B·N − 10000·Σ a_i, where r₀ = p/10000.

When K reached exactly zero, version 1 declared the null hypothesis false with certainty. At K = 0 the null can still be true: it holds if every undrawn image scores zero. So version 1 could reject a true null.

On two synthetic networks of 80 images built to reach this case, every position of the one decisive image was enumerated. Version 1 then accepted wrongly in 18.75% of sampling orders and showed a wrong shortfall in 20%. Version 1.1 does neither.

## What version 1.1 changes

The three boundary cases are decided in exact integer arithmetic:

- **K < 0:** reject with certainty.
- **K = 0:** place no bet.
- **K ≥ B × (undrawn images):** cannot reject.

Requirements that are not multiples of 0.0001 are refused. Nothing else changed.

Version 1.1 agrees with an exact-fraction reference on 431 test populations. A replay of the version 1 path inside the version 1.1 code reproduces the archived version 1 outcome shares exactly.

## Effect on the evaluation

All 10,402 cells were rerun, each over 2,000 sampling orders (20.8 million audits). Across them, 16 sampling orders in 13 cells changed outcome. No cell's acceptance rate changed by more than 0.0005.

The comparison rules and the registered evidence sources do not use this code, so they are unchanged.

The manuscript reports every audit result from version 1.1, in Section 4.7.
