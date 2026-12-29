#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 93: submit one LN teacher's cut passes as a chain that survives a master reboot:
#   GPU job (1 GPU, short): scripts/_item93_cuts_20261203.sh, afterany on the teacher row (it checks the checkpoint itself)
#   CPU job: scripts/_item93_cut_checks_20261203.sh, afterok on the GPU job
#     l2n: teacher 37557 (74b, done), epoch 30    tacc / w2n / p2n: the item 93 teacher recorded in /home/koyama/data/item93
# Records "<GPU job> checks <CPU job>" in /home/koyama/data/item93/cuts_<teacher> and refuses a second submission.
#   bash scripts/_item93_launch_cuts_20261203.sh <l2n|tacc|w2n|p2n>          (DRY=1 prints the commands only)
set -u
cd /home/koyama/code/ST3D/tools
W=${1:?usage: _item93_launch_cuts_20261203.sh l2n|tacc|w2n|p2n}
OUT=/home/koyama/data/item93
case $W in
  l2n)  J=37557; EP=30;;
  tacc) J=$(cut -d' ' -f1 $OUT/t_acc 2>/dev/null); EP=20;;
  w2n)  J=$(cut -d' ' -f1 $OUT/t_w2n 2>/dev/null); EP=7;;
  p2n)  J=$(cut -d' ' -f1 $OUT/t_p2n 2>/dev/null); EP=115;;
  *) echo "unknown teacher $W" >&2; exit 1;;
esac
[ -n "$J" ] || { echo "the $W teacher is not submitted yet" >&2; exit 1; }
DEP=(); squeue -h -j $J -o %i 2>/dev/null | /usr/bin/grep -qx $J && DEP=(--dependency=afterany:$J --kill-on-invalid-dep=yes)
GCMD=(scripts/submit.sh "${DEP[@]}" --partition=a6000_ada,a6000 --gres=gpu:1 --cpus-per-task=8 --mem=96G --time=04:00:00
      --exclude=node03 --job-name=i93cut$W --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt
      --wrap="bash scripts/_item93_cuts_20261203.sh $W $J $EP")
GNOTE="Item 93 (T05 §5) cut passes of LN teacher $W (job $J, epoch $EP): rule B source-val and rule A target-train passes at floor 0.0001, no W&B"
if [ "${DRY:-0}" = 1 ]; then echo "WANDB_NOTES=\"$GNOTE\" ${GCMD[*]}"; exit 0; fi
[ -e $OUT/cuts_$W ] && { echo "$OUT/cuts_$W exists: already submitted ($(cat $OUT/cuts_$W))" >&2; exit 1; }
Q=$(squeue -u koyama -h | wc -l)
[ $((Q + 2)) -le 18 ] || { echo "only $((18 - Q)) submissions left under 18, need 2" >&2; exit 2; }
jid() { sed -n 's/^submitted job \([0-9]*\):.*/\1/p'; }
G=$(WANDB_NOTES="$GNOTE" "${GCMD[@]}" < /dev/null | tee /dev/stderr | jid)
[ -n "$G" ] || { echo "GPU cut-pass job not submitted" >&2; exit 3; }
echo "$G checks none" > $OUT/cuts_$W
K=$(WANDB_NOTES="CPU only, no W&B: item 93 (T05 §5) cut rules, application, target dumps and load checks of LN teacher $W (passes of job $G)" \
  scripts/submit.sh --dependency=afterok:$G --kill-on-invalid-dep=yes --partition=a100,a6000_ada --cpus-per-task=4 --mem=48G \
  --time=02:00:00 --job-name=i93chk$W --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt \
  --wrap="bash scripts/_item93_cut_checks_20261203.sh $W $G" < /dev/null | tee /dev/stderr | jid)
echo "$G checks ${K:-none}" > $OUT/cuts_$W
echo "item93 cuts $W: GPU $G (teacher $J epoch $EP${DEP:+, afterany}), checks ${K:-none}"
