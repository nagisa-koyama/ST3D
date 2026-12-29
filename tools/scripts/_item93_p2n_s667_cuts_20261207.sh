#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 93, P_s->N SEED 667 (this session's user approved 2026-12-07 ~01:17 JST: a second seed,
# every stage of P_s->N, the teacher included): cut passes of the seed-667 LN teacher, GPU part.
# A copy of the p2n branch of scripts/_item93_cuts_20261203.sh (seed 666: job 38288) with ONLY the output directories
# changed (item93_s667_p2n_* instead of item93_p2n_*, so seed 666's outputs are never touched and seed 666's
# glob item93_p2n_* does not match these). The rules were pre-declared in 20261004_01 §5e and run with the tools unchanged
# (decision B). The teacher AS TRAINED (no AdaBN; it has no BN), score floor 0.0001, no W&B, ONE GPU:
#   rule B (SCORE_THRESH): PandaSet val through the scan pattern (rule_b_pandaset_val.py, P-PL's tool), a 2-batch smoke first
#   rule A (NEG_THRESH):   nuScenes train through the P_s->N student config's own target block
# Both passes read the seed-666 student config: its SELF_TRAIN cut lines are not read by either pass
# (generate_pseudo_labels.py overrides SCORE_THRESH / NEG_THRESH with --thresh; rule_b_pandaset_val.py reads DATA_CONFIG and
# SELF_TRAIN.MODEL_TEACHER only), and the seed-667 student config does not exist before these cuts.
# The checkpoint is resolved HERE, at run time, from the teacher job's own log (analysis/ckpt_of_job.sh).
# The rules, the cut application, the target dump and the load checks follow on CPU:
# scripts/_item93_p2n_s667_cut_checks_20261207.sh.
#   bash scripts/_item93_p2n_s667_cuts_20261207.sh <teacher job> <epoch>      (inside a 1-GPU allocation)
# Exit non-zero if any pass fails. Do not edit while a job runs it.
set -u
J=${1:?usage: _item93_p2n_s667_cuts_20261207.sh <teacher job> <epoch>}; EP=${2:?epoch}
cd /home/koyama/code/ST3D/tools
CK=$(bash analysis/ckpt_of_job.sh $J $EP) || { echo "no epoch-$EP checkpoint for job $J" >&2; exit 1; }
CK=${CK/\/home\/koyama\/data/\/storage}
SIF=/home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif
P=analysis/pseudo_label_threshold
F=$P/cfgs
C=cfgs/da-ieee-access-analysis/item93
BIND="--bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D"
OUT=/storage/pseudo_labels/item93_s667_p2n
H=/home/koyama/data/pseudo_labels/item93_s667_p2n
FAIL=0
echo "=== item 93 cut passes p2n SEED 667: teacher $J epoch $EP, $CK; live HEAD $(git rev-parse --short HEAD) ($(date '+%F %T')) ==="
gen() {  # cfg out
  singularity exec --nv $BIND "$SIF" python $P/generate_pseudo_labels.py --cfg_file "$1" --teacher_ckpt "$CK" \
    --out_dir "$2" --thresh 0.0001
  local rc=$?; echo "gen $2 exit $rc ($(date '+%T'))"; [ $rc -eq 0 ] || FAIL=$((FAIL + 1))
}
ST=$C/centerpoint-item93-s-ringpattern-st3d-pandaset2nuscenes.yaml
mkdir -p ${H}_pandaset_val_ringpattern_smoke ${H}_pandaset_val_ringpattern
singularity exec --nv $BIND "$SIF" python $P/rule_b_pandaset_val.py --cfg_file $ST --teacher_ckpt "$CK" \
  --out_dir ${OUT}_pandaset_val_ringpattern_smoke --check 4 --max_batches 2 | tee ${H}_pandaset_val_ringpattern_smoke/rule_b.txt
rc=${PIPESTATUS[0]}; echo "rule B smoke exit $rc"
if [ $rc -eq 0 ]; then
  singularity exec --nv $BIND "$SIF" python $P/rule_b_pandaset_val.py --cfg_file $ST --teacher_ckpt "$CK" \
    --out_dir ${OUT}_pandaset_val_ringpattern --check 20 | tee ${H}_pandaset_val_ringpattern/rule_b.txt
  rc=${PIPESTATUS[0]}; echo "rule B pandaset val exit $rc"
fi
[ $rc -eq 0 ] || FAIL=$((FAIL + 1))
gen $ST ${OUT}_nuscenes_train
echo "=== item 93 cut passes p2n SEED 667 done: $FAIL failed ($(date '+%F %T')) ==="
[ $FAIL -eq 0 ]
