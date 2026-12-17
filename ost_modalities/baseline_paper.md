# SAFER input contribution

The primary comparison uses three classifiers with identical TCN layout.
E1 is the frozen combined C model. E2 and E3 were fitted separately,
with only the pose graph or only the four bounding-box channels active.
Use original validation Macro-F1 and the paired changes under random
removal of 10 to 50 percent of visible joints. E3 is a negative control.
The audit scalar is the equal mean over six levels, not a training objective.

Two extra interventions disable a branch of E1 at inference using the
original weights. These are off-distribution sensitivity diagnostics.
They are not substitutes for the independently fitted controls.
