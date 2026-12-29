#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 93: submit one pair's stage 3 rows at seed 666, 2 GPUs x 3 (global batch 6, the launcher's
# --batch_size; this session's user 2026-12-05 「s/stepが速い方を」 after the pace diagnosis 38386 / 38387: 0.88 s per step against
# 2.44 at 1 GPU x 6; LayerNorm has no batch statistics, so the layouts are the same experiment; no --sync_bn, which NORM_SWAP
# refuses), init and frozen teacher = the pair's stage 1+2 LN teacher:
#   3b  the student config as it stands (pseudo-label loss on)
#   3a  the same command plus --set SELF_TRAIN.TAR.LOSS_WEIGHT 0.0 (item 46's E twin)
#     n2k, n2w: T_acc epoch 20 (20 ep)   w2n: W->N teacher epoch 7 (7 ep)   p2n: P_s->N teacher epoch 115 (115 ep)
#     l2n: 37557 epoch 30 (30 ep)
# Refuses unless: the teacher's checkpoint exists; the pair's config no longer says CUTS PENDING; analysis/item93_checks.py
# passes; check 3 was read as passed (/home/koyama/data/item93/check3 exists, written by hand after reading it); the caps
# allow two more long GPU jobs (koyama's total <= 18, long GPU jobs <= 12). Records /home/koyama/data/item93/s_<pair>.
#   bash scripts/_item93_launch_students_20261203.sh <n2k|n2w|w2n|p2n|l2n>          (DRY=1 prints the commands only)
set -u
cd /home/koyama/code/ST3D/tools
N=${1:?usage: _item93_launch_students_20261203.sh n2k|n2w|w2n|p2n|l2n}
D=cfgs/da-ieee-access-analysis/item93
OUT=/home/koyama/data/item93
case $N in
  n2k) CFG=$D/centerpoint-item93-s-accum-st3d-nuscenes2kitti.yaml; TJ=$(cut -d' ' -f1 $OUT/t_acc 2>/dev/null); EP=20
       T=1-12:00:00; REF=27566;;
  n2w) CFG=$D/centerpoint-item93-s-accum-st3d-nuscenes2waymo.yaml; TJ=$(cut -d' ' -f1 $OUT/t_acc 2>/dev/null); EP=20
       T=2-00:00:00; REF=27704;;
  w2n) CFG=$D/centerpoint-item93-s-ringpattern-st3d-waymo2nuscenes.yaml; TJ=$(cut -d' ' -f1 $OUT/t_w2n 2>/dev/null); EP=7
       T=2-00:00:00; REF=29334;;
  p2n) CFG=$D/centerpoint-item93-s-ringpattern-st3d-pandaset2nuscenes.yaml; TJ=$(cut -d' ' -f1 $OUT/t_p2n 2>/dev/null); EP=115
       T=1-06:00:00; REF=30230;;
  l2n) CFG=$D/centerpoint-item93-s-st3d-lyft2nuscenes.yaml; TJ=37557; EP=30; T=1-12:00:00; REF=27594;;
  *) echo "unknown pair $N" >&2; exit 1;;
esac
[ -n "$TJ" ] || { echo "the $N teacher is not submitted yet" >&2; exit 1; }
CK=$(bash analysis/ckpt_of_job.sh $TJ $EP) || { echo "no epoch-$EP checkpoint of teacher $TJ" >&2; exit 1; }
CK=${CK/\/home\/koyama\/data/\/storage}
NOTE="Item 93 (T05 §5; this session's user approved), ANALYSIS (the stack was composed after target-label results on these pairs): stage 3 of $N, teacher $TJ epoch $EP (LN, frozen, one pass), cuts rule B / rule A; seed 666, 2 GPUs x 3, $EP ep, as $REF otherwise"
cmd() {  # 3a|3b
  local c=(scripts/submit.sh --partition=a6000_ada,a6000 --gres=gpu:2 --cpus-per-task=20 --mem=150G --time=$T --exclude=node03
           --job-name=i93${N}$1 scripts/run_sourceonly_2gpu.sh $CFG 20261203_item93 i93_${N}_$1_s666
           --pretrained_model $CK --pretrained_model_teacher $CK --seed 666)
  [ $1 = 3a ] && c+=(--set SELF_TRAIN.TAR.LOSS_WEIGHT 0.0)
  printf '%s\n' "${c[@]}"
}
if [ "${DRY:-0}" = 1 ]; then for s in 3b 3a; do echo "$s: $(cmd $s | tr '\n' ' ')"; done; exit 0; fi
[ -e $OUT/s_$N ] && { echo "$OUT/s_$N exists: already submitted ($(cat $OUT/s_$N))" >&2; exit 1; }
/usr/bin/grep -q "CUTS PENDING" $CFG && { echo "$CFG still says CUTS PENDING" >&2; exit 1; }
[ -e $OUT/check3 ] || { echo "check 3 has not been read as passed ($OUT/check3 missing)" >&2; exit 1; }
singularity exec /home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif python analysis/item93_checks.py 2>&1 \
  | /usr/bin/grep -v " is loaded" | tail -1 | /usr/bin/grep -q "ALL ITEM-93 CONFIG CHECKS PASSED" \
  || { echo "analysis/item93_checks.py does not pass" >&2; exit 1; }
Q=$(squeue -u koyama -h | wc -l)
[ $((Q + 2)) -le 18 ] || { echo "only $((18 - Q)) submissions left under 18, need 2" >&2; exit 2; }
G=$(squeue -u koyama -h -o "%b %l" | awk '$1 ~ /gpu/ { n = split($2, t, ":"); if ($2 ~ /-/ || (n == 3 && t[1] + 0 >= 12)) c++ } END { print c + 0 }')
# LONG_CAP: 12 by the standing rule; 13 allowed by this session's user for item 93 and item 98 phase 1 (2026-12-05, T05 item 98)
[ $((G + 2)) -le ${LONG_CAP:-12} ] || { echo "$G long GPU jobs in the queue; two more exceed ${LONG_CAP:-12}" >&2; exit 2; }
jid() { sed -n 's/^submitted job \([0-9]*\):.*/\1/p'; }
mapfile -t CB < <(cmd 3b); mapfile -t CA < <(cmd 3a)
B=$(WANDB_NOTES="$NOTE; 3b (pseudo-label loss on)" "${CB[@]}" < /dev/null | tee /dev/stderr | jid)
[ -n "$B" ] || { echo "3b not submitted" >&2; exit 3; }
echo "3b $B 3a none" > $OUT/s_$N
A=$(WANDB_NOTES="$NOTE; 3a (item 46's E twin of $B: TAR.LOSS_WEIGHT 0.0)" "${CA[@]}" < /dev/null | tee /dev/stderr | jid)
echo "3b $B 3a ${A:-none}" > $OUT/s_$N
echo "item93 $N: 3b $B, 3a ${A:-none} (teacher $TJ epoch $EP)"
