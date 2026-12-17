# SAFER validation replay

A and C use the reference GCN-TCN, B and D use Masked GCN-TCN.
C and D used random joint deletion in training. This task replays the saved
weights on 1,070 validation windows. It never trains or selects a checkpoint.
Remove 0 to 50 percent of originally visible window-frame-joint entries
in steps of 10 percent. Keep motion unchanged. Use one unmodified pass
and five paired permutations per nonzero level (2026 through 2030).
The Open-ScientistTwo audit score averages the six level means equally.
The original study reports each level separately. Masks are independent
of identity and do not simulate contiguous occlusion.
