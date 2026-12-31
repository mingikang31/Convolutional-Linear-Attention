# The FLICK configurations of the diffusion runs (Diffusion/DiT/experiments/20-23) and the 3D runs
# (3D-problems/experiments/flick_configs.sh), sourced by scripts 07-09.
# All: elu+1 feature map, pointwise Q/K/V and head projections. The Q/K/V init is matched to the other attention types
# by --attn-same-init (on by default); diffusion does the same with --attn-init fused.
FLICK_NAMES=(flick_linear flick_regional2 flick_conv3 flick_static3)
declare -A FLICK_FLAGS=(
  [flick_linear]="--attention flick --attn-flick-readout sector --attn-flick-k 1"                            # 20
  [flick_regional2]="--attention flick --attn-flick-readout sector --attn-flick-k 2"                         # 21
  [flick_conv3]="--attention flick --attn-flick-readout conv --attn-flick-k 3 --attn-flick-reduction 8"      # 22
  [flick_static3]="--attention flick --attn-flick-readout static --attn-flick-k 3"                           # 23
)
