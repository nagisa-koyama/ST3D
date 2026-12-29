#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 93 (design fixed 2026-12-03 13:09 JST before any row; this session's user approved all
# seven pairs): submit ONE stage 1+2 LayerNorm teacher at seed 666, 1 GPU x 6, with its successor.
#   t_acc  accumulation (27468) + LN, N->K and N->W; successor: 1-GPU evaluation on KITTI (procedure check against the in-run
#          value) and on Waymo val through the N->W twin (scripts/_item93_eval_tacc_20261203.sh)
#   t_w2n  W->N thinning (27807) + LN          t_p2n  P_s->N thinning (28034) + LN
#   t_f2s  P_f->P_s thinning in the cone (29330) + LN; successor: rule A in the cone on Pandar64 val (CPU)
#   t_s2f  P_s->P_f accumulation N = 4 (29327) + LN, STAGE_PANDASET=1; successor: rule A in the cone on PandarGT val (CPU)
# Records the row in /home/koyama/data/item93/<name> (refuses a second submission). DRY=1 prints the commands only.
#   bash scripts/_item93_launch_teacher_20261203.sh <t_acc|t_w2n|t_p2n|t_f2s|t_s2f>
set -u
cd /home/koyama/code/ST3D/tools
N=${1:?usage: _item93_launch_teacher_20261203.sh t_acc|t_w2n|t_p2n|t_f2s|t_s2f}
D=cfgs/da-ieee-access-analysis/item93
OUT=/home/koyama/data/item93
ENV=""
case $N in
  t_acc) CFG=$D/centerpoint-item93-t-accum-nuscenes2kitti.yaml; EP=20; T=2-00:00:00; REF=27468
         WHAT="N->K and N->W: 27468's accumulation (Boston 15 / Singapore 10) + LN, 20 ep";;
  t_w2n) CFG=$D/centerpoint-item93-t-ringpattern-waymo2nuscenes.yaml; EP=7; T=2-00:00:00; REF=27807
         WHAT="W->N: 27807's scan-pattern thinning + LN, 7 ep";;
  t_p2n) CFG=$D/centerpoint-item93-t-ringpattern-pandaset2nuscenes.yaml; EP=115; T=1-12:00:00; REF=28034
         WHAT="P_s->N: 28034's scan-pattern thinning + LN, 115 ep";;
  t_f2s) CFG=$D/centerpoint-item93-t-conecorr-flash2spin.yaml; EP=115; T=1-12:00:00; REF=29330; SPEC=0:true
         WHAT="P_f->P_s: 29330's thinning in the cone + LN, 115 ep (stages 1+2 only, decision E)";;
  t_s2f) CFG=$D/centerpoint-item93-t-accum-spin2flash.yaml; EP=115; T=3-00:00:00; REF=29327; SPEC=1:true; ENV="STAGE_PANDASET=1"
         WHAT="P_s->P_f: 29327's accumulation N = 4 + LN, 115 ep (stages 1+2 only, decision E)";;
  *) echo "unknown teacher $N" >&2; exit 1;;
esac
[ -f $CFG ] || { echo "missing $CFG" >&2; exit 1; }
NOTE="Item 93 (T05 §5, design fixed 2026-12-03 13:09 JST; this session's user approved), ANALYSIS (the stack was composed after target-label results on these pairs): stage 1+2 teacher, $WHAT; seed 666, 1 GPU x 6, as $REF otherwise (analysis/item93_checks.py)."
CMD=(scripts/submit.sh --partition=a6000_ada,a6000 --gres=gpu:1 --cpus-per-task=10 --mem=150G --time=$T --exclude=node03
     --job-name=i93$N scripts/run_sourceonly_2gpu.sh $CFG 20261203_item93 i93_${N}_s666 --seed 666)
if [ "${DRY:-0}" = 1 ]; then echo "$ENV WANDB_NOTES=\"$NOTE\" ${CMD[*]}"; exit 0; fi
[ -e $OUT/$N ] && { echo "$OUT/$N exists: $N already submitted ($(cat $OUT/$N))" >&2; exit 1; }
Q=$(squeue -u koyama -h | wc -l)
NS=2; case $N in t_w2n|t_p2n) NS=1;; esac                        # the row, plus a successor where one exists
[ $((Q + NS)) -le 18 ] || { echo "only $((18 - Q)) submissions left under 18, need $NS" >&2; exit 2; }
G=$(squeue -u koyama -h -o "%b %l" | awk '$1 ~ /gpu/ { n = split($2, t, ":"); if ($2 ~ /-/ || (n == 3 && t[1] + 0 >= 12)) c++ } END { print c + 0 }')
[ $((G + 1)) -le 12 ] || { echo "$G long GPU jobs in the queue; one more exceeds 12" >&2; exit 2; }
mkdir -p $OUT
J=$(env $ENV WANDB_NOTES="$NOTE" "${CMD[@]}" < /dev/null | tee /dev/stderr | sed -n 's/^submitted job \([0-9]*\):.*/\1/p')
[ -n "$J" ] || { echo "row not submitted" >&2; exit 3; }
echo $J > $OUT/$N
case $N in
  t_acc) S=$(WANDB_NOTES="Item 93 evaluation successor of $J (T_acc): KITTI rescore at epoch 20 (procedure check against the in-run value) and Waymo val through the N->W twin" \
           scripts/submit.sh --dependency=afterany:$J --kill-on-invalid-dep=yes --partition=a6000_ada,a6000 --gres=gpu:1 \
           --cpus-per-task=8 --mem=96G --time=04:00:00 --job-name=i93evacc --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
           --wrap="bash scripts/_item93_eval_tacc_20261203.sh $J" < /dev/null | tee /dev/stderr | sed -n 's/^submitted job \([0-9]*\):.*/\1/p');;
  t_f2s|t_s2f) S=$(WANDB_NOTES="CPU only, no W&B: item 93 (T05 §5) rule A in the cone of teacher $N ($J), epoch $EP" \
           scripts/submit.sh --dependency=afterany:$J --kill-on-invalid-dep=yes --partition=a100,a6000_ada --cpus-per-task=4 \
           --mem=24G --time=03:00:00 --job-name=i93ra${N#t_} --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
           --wrap="bash analysis/pandaset_rule_a_of_jobs.sh $OUT/rulea_$N.txt ${N}_s666=$J:$EP:$SPEC" < /dev/null | tee /dev/stderr | sed -n 's/^submitted job \([0-9]*\):.*/\1/p');;
  *) S=none;;
esac
echo "$J successor $S" > $OUT/$N
echo "item93 $N: row $J, successor $S"
