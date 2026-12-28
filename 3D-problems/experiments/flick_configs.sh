# The FLICK configurations of the diffusion runs (Diffusion/DiT/experiments/20-23), sourced by scripts 11-13.
# All: elu+1 feature map, pointwise Q/K/V and head projections. Diffusion's --attn-init fused has no counterpart here:
# the 3D models keep PyTorch's default init, where Q/K/V already start at the same scale in every attention.
FLICK_NAMES=(flick_linear flick_regional2 flick_conv3 flick_static3)
declare -A FLICK_FLAGS=(
  [flick_linear]="--attention flick --attn-flick-readout sector --attn-flick-k 1"                            # 20
  [flick_regional2]="--attention flick --attn-flick-readout sector --attn-flick-k 2"                         # 21
  [flick_conv3]="--attention flick --attn-flick-readout conv --attn-flick-k 3 --attn-flick-reduction 8"      # 22
  [flick_static3]="--attention flick --attn-flick-readout static --attn-flick-k 3"                           # 23
)
