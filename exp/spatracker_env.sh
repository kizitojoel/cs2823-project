# Shared settings for SpatialTrackerV2 jobs. Source this (after setting ROOT) before running anything that uses it.
# Caches live on lab storage so downloads survive failed jobs and never need repeating.
CACHE_ROOT=/n/holylabs/kempner_undergrads/Lab/jkizito/cs2823-project/cache
export PIP_CACHE_DIR=$CACHE_ROOT/pip
export HF_HOME=$CACHE_ROOT/hf
export TORCH_HOME=$CACHE_ROOT/torch
export PYTHONNOUSERSITE=1
SPATRACK_ENV=spatrack2
SPATRACK_REPO=$ROOT/third_party/SpaTrackerV2
