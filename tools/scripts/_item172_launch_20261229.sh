#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 172: the missing-return swap (item 35g's threshold model) on PandaSet's forward raster sensor
# PandarGT, seeds 666 / 667 (approved by this session's user, 2026-12-29 ~13:49 JST). Labelled ANALYSIS (PandaSet TRAIN labels).
# Each training: item 73's launch (R1's recipe, 115 epochs, 1 GPU x 6, 10 CPUs, 150G, --seed, a6000 generation, in-run evaluation in
# the cone) with one BLAS thread per loader process (speed only; the number of loader processes is R1's).
# Then rule A of both rows (CPU), the AdaBN evaluation of both rows with item 100's procedure (1 GPU; its first row repeats
# item 100's O seed 666, 81.39 on record) and rule A of those (CPU).
#   bash scripts/_item172_launch_20261229.sh          (from ST3D/tools, on the master)
# Records the job ids in /home/koyama/data/item172/jobs.tsv. Do not edit while a submission runs it.
set -euo pipefail
cd /home/koyama/code/ST3D/tools
CFG=cfgs/da-ieee-access-analysis/item73/centerpoint-item73-r11-reflection.yaml
EVAL=cfgs/da-ieee-access/centerpoint-pandaset-flash2flash.yaml
OUT=/home/koyama/data/item172
LOGS="--output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt"
SIF="singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D /home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif"
jid() { sed -n 's/^submitted job \([0-9]*\):.*/\1/p'; }
[ ! -s $OUT/jobs.tsv ] || { echo "already submitted: $(tr '\n' ' ' < $OUT/jobs.tsv)" >&2; exit 2; }
H="Item 172 (T05 §5), labelled ANALYSIS (PandaSet TRAIN labels), PandarGT with nuScenes' rate of missing returns"
declare -A J O=([666]=29328 [667]=29603)
for S in 666 667; do
  J[$S]=$(WANDB_NOTES="$H: training clouds only, item 35g's threshold model (REFLECTION_DROP), E / T / Q in the config. Seed $S. Term = AP(R1 ${O[$S]}) - AP(this row), Car BEV R40 IoU 0.7 on unperturbed val in the cone, rule A (CPU successor)." \
    scripts/submit.sh --partition=a6000_ada,a6000 --exclude=node[01-03] --gres=gpu:1 --cpus-per-task=10 --mem=150G --time=1-00:00:00 \
    --job-name=i172mr$S $LOGS \
    --wrap="export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; bash scripts/run_sourceonly_2gpu.sh $CFG 20261229_item172 i172_r11_s$S --seed $S" < /dev/null | tee /dev/stderr | jid)
  [ -n "${J[$S]}" ] || { echo "submission of seed $S failed" >&2; exit 3; }
  echo "train_s$S ${J[$S]}" >> $OUT/jobs.tsv
done
A=${J[666]}; B=${J[667]}
R=$(WANDB_NOTES="CPU only, no W&B: item 172 (T05 §5) rule-A rescoring in the cone, rows $A / $B" scripts/submit.sh --dependency=afterany:$A:$B \
  --kill-on-invalid-dep=yes --partition=a100,a6000_ada --exclude=node[01-03] --cpus-per-task=4 --mem=24G --time=03:00:00 --job-name=i172ra $LOGS \
  --wrap="bash analysis/pandaset_rule_a_of_jobs.sh $OUT/rulea.txt r11_s666=$A:115:1:true r11_s667=$B:115:1:true" < /dev/null | tee /dev/stderr | jid)
echo "rule_a $R" >> $OUT/jobs.tsv
row() { echo "C=\$(bash analysis/ckpt_of_job.sh $1 115) && bash analysis/adabn_eval.sh $EVAL \$C target 1.0 $2 --extra_tag $2 --eval_tag $2"; }
E=$(WANDB_NOTES="$H: AdaBN evaluation, item 100's procedure (1,000 strided frames of the unperturbed TRAIN split, no labels), rows $A / $B; first O 29328 again (81.39 on record)." \
  scripts/submit.sh --dependency=afterany:$A:$B --kill-on-invalid-dep=yes --partition=a6000_ada,a6000 --exclude=node[01-03] --gres=gpu:1 \
  --cpus-per-task=8 --mem=96G --time=03:00:00 --job-name=i172ada $LOGS \
  --wrap="F=0; ($(row 29328 i172_G_O_s666)) || F=1; ($(row $A i172_G_R11_s666)) || F=1; ($(row $B i172_G_R11_s667)) || F=1; exit \$F" < /dev/null | tee /dev/stderr | jid)
echo "adabn $E" >> $OUT/jobs.tsv
D=/home/koyama/code/ST3D/output/da-ieee-access/centerpoint-pandaset-flash2flash
python3 - "$D" "$A" "$B" > $OUT/rows_adabn.json <<'P'
import json, sys
d, a, b = sys.argv[1:]
print(json.dumps([['%s (job %s) AdaBN' % (t, j), '%s/%s/eval/epoch_115/%s/result.pkl' % (d, t, t), 1, True]
                  for t, j in (('i172_G_O_s666', 29328), ('i172_G_R11_s666', a), ('i172_G_R11_s667', b))], indent=1))
P
Q=$(WANDB_NOTES="CPU only, no W&B: item 172 (T05 §5) rule-A rescoring in the cone of the AdaBN evaluations of $E" scripts/submit.sh \
  --dependency=afterok:$E --kill-on-invalid-dep=yes --partition=a100,a6000_ada --exclude=node[01-03] --cpus-per-task=4 --mem=24G --time=03:00:00 \
  --job-name=i172raA $LOGS --wrap="$SIF python3 analysis/pandaset_eval_protocols.py --rows_json $OUT/rows_adabn.json --protocols as_scored rule_A --iou05 > $OUT/rulea_adabn.txt" \
  < /dev/null | tee /dev/stderr | jid)
echo "rule_a_adabn $Q" >> $OUT/jobs.tsv
tr '\n' ' ' < $OUT/jobs.tsv; echo
