#!/usr/bin/env bash
# Item 98 batch 2 (experiments_md 20261003_05 §5 item 98; this session's user 2026-12-06 ~11:50 JST: phase 2's oracles and
# Waymo's P / L / C1 at seed 666, 1 GPU x 6, IA-SSD ahead of 38469 / 38470 / 38472 and the jobs behind them).
#
# Submits each row below, in order, when the queue has a free submit slot (Slurm allows 20 jobs, pending included), then
# puts the held jobs behind every item-98 job (Dependency=after: they start only once all item-98 rows have started) and
# releases them. A submitter, not a job: run it in the BACKGROUND on the master node.
#
#   nohup bash scripts/_item98_batch2_submit_20261206.sh >> /home/koyama/data/item98/batch2_submit.log 2>&1 &
#
# Safe to re-run after a master reboot: a row whose marker file /home/koyama/data/item98/submitted/<name> exists is not
# submitted again (the marker holds its job id), and the release step is repeated harmlessly. DRY=1 prints the commands.
set -u
cd /home/koyama/code/ST3D/tools
MARK=/home/koyama/data/item98/submitted
mkdir -p "$MARK"
LIMIT=${LIMIT:-20}
POLL=${POLL:-120}
DRY=${DRY:-0}
HELD="38469 38470 38472"
BATCH1="38482 38483 38484"
A=cfgs/da-ieee-access-analysis/item98
D=/home/koyama/data/item98
L=scripts/run_sourceonly_2gpu.sh
TAG=20261206_item98

# name | cpus | mem | time | wrap | notes
ROWS=(
"i98WLx4|10|150G|20:00:00|bash $L $A/iassd-x4-latcount-pb-waymo2nuscenes.yaml $TAG i98_W_L_x4_s666; bash scripts/_item98_waymo_scorings_20261206.sh \$SLURM_JOB_ID L; python3 analysis/item98_row_read.py \$SLURM_JOB_ID \$SLURM_JOB_ID L $D|Item 98 batch 2 (T05 §5 item 98; this session's user 2026-12-06), ANALYSIS: Waymo LATTICE-AND-COUNT row L of the x4 IA-SSD grid = rule PB's W->N C1 30415 + CenterPoint's L keys (reference = the lattice row, counted in grid) + the x4 NPOINT_LIST of the Waymo oracle 38380, training budget 20,480 (census 38485); 1 GPU x 6, seed 666, 7 epochs; then Waymo-val scorings at epoch 7, twice, and the reader (mean; O - L beside)"
"i98P64Ox4|10|150G|28:00:00|bash $L $A/iassd-x4-oracle-pb-pandar64.yaml $TAG i98_P64_O_x4_s666; bash analysis/pandaset_rule_a_of_jobs.sh $D/item98_P64_O.txt P64_O=\$SLURM_JOB_ID:115:0:false|Item 98 batch 2 (T05 §5 item 98; this session's user 2026-12-06), ANALYSIS (oracle, target labels): Pandar64 ORACLE of the x4 IA-SSD grid, PandaSet's Pandar64 train -> Pandar64 val over 360 deg, the data of CenterPoint 26389, budget 114,688 (census 38485), MODEL = 38380's except mean_size; 1 GPU x 6, seed 666, 115 epochs; gate = rule A of the epoch-115 in-run result.pkl against 76.67 / 64.26"
"i98PGTOx4|10|150G|24:00:00|bash $L $A/iassd-x4-oracle-pb-pandargt.yaml $TAG i98_PGT_O_x4_s666; bash analysis/pandaset_rule_a_of_jobs.sh $D/item98_PGT_O.txt PGT_O=\$SLURM_JOB_ID:115:1:true|Item 98 batch 2 (T05 §5 item 98; this session's user 2026-12-06), ANALYSIS (oracle, target labels): PandarGT ORACLE of the x4 IA-SSD grid, PandarGT train -> PandarGT val in its 60 deg cone, the data of CenterPoint 29328 / 29329, budget 73,728 (census 38485), MODEL = 38380's except mean_size; 1 GPU x 6, seed 666, 115 epochs; gate = rule A of the epoch-115 in-run result.pkl in the cone against 76.75 / 62.76"
"i98L40Ox4|6|96G|16:00:00|bash $L $A/iassd-x4-oracle-pb-lyft40.yaml $TAG i98_L40_O_x4_s666; C=\$(bash analysis/ckpt_of_job.sh \$SLURM_JOB_ID 30) && bash analysis/eval_checkpoint.sh $A/iassd-x4-oracle-pb-lyft40.yaml \$C i98_L40_O_x4_s666_\${SLURM_JOB_ID}_r2 20261206_i98|Item 98 batch 2 (T05 §5 item 98; this session's user 2026-12-06), ANALYSIS (oracle, target labels): Lyft-40 ORACLE of the x4 IA-SSD grid, the data of CenterPoint O_L40 31978, budget 69,632 (census 38485), MODEL = 38380's except mean_size; 1 GPU x 6, seed 666, 30 epochs; then one re-scoring of epoch 30; gate = mean of the in-run scoring and the re-scoring against 71.60 / 54.94"
"i98L64Ox4|6|96G|08:00:00|bash $L $A/iassd-x4-oracle-pb-lyft64.yaml $TAG i98_L64_O_x4_s666; C=\$(bash analysis/ckpt_of_job.sh \$SLURM_JOB_ID 30) && bash analysis/eval_checkpoint.sh $A/iassd-x4-oracle-pb-lyft64.yaml \$C i98_L64_O_x4_s666_\${SLURM_JOB_ID}_r2 20261206_i98|Item 98 batch 2 (T05 §5 item 98; this session's user 2026-12-06), ANALYSIS (oracle, target labels): Lyft-64 ORACLE of the x4 IA-SSD grid, the data of CenterPoint O_L64 31976, budgets 114,688 / 110,592 (census 38485), MODEL = 38380's except mean_size; 1 GPU x 6, seed 666, 30 epochs; then one re-scoring of epoch 30; gate = mean of the in-run scoring and the re-scoring against 57.34 / 35.28"
)

queued() { squeue -u koyama -h | wc -l; }

for row in "${ROWS[@]}"; do
  IFS='|' read -r name cpus mem tlim wrap notes <<< "$row"
  if [ -s "$MARK/$name" ]; then echo "$(date '+%F %T') $name already submitted as $(cat "$MARK/$name")"; continue; fi
  while [ "$(queued)" -ge "$LIMIT" ]; do sleep "$POLL"; done
  cmd=(scripts/submit.sh --partition=a6000_ada,a6000,a100 --exclude='node[01-03]' --gres=gpu:1 --cpus-per-task="$cpus"
       --mem="$mem" --time="$tlim" --job-name="$name" --output=logs/output_%j_%x.txt --error=logs/error_%j_%x.txt
       --wrap="$wrap")
  if [ "$DRY" = 1 ]; then printf '%q ' "${cmd[@]}"; echo; continue; fi
  outl=$(WANDB_NOTES="$notes" "${cmd[@]}")
  jid=$(sed -n 's/^submitted job \([0-9]*\):.*/\1/p' <<< "$outl")
  if [ -z "$jid" ]; then echo "$(date '+%F %T') $name: submission FAILED: $outl" >&2; exit 1; fi
  echo "$jid" > "$MARK/$name"
  echo "$(date '+%F %T') $name submitted as $jid"
done
[ "$DRY" = 1 ] && exit 0

# Every item-98 row is in: the held jobs go behind all of them, then are released.
ALL="$BATCH1"; for row in "${ROWS[@]}"; do ALL="$ALL $(cat "$MARK/${row%%|*}")"; done
DEP="after:$(echo $ALL | tr ' ' ':')"
for j in $HELD; do
  if squeue -h -j "$j" -o %T 2>/dev/null | /usr/bin/grep -q PENDING; then
    scontrol update JobId="$j" Dependency="$DEP" && scontrol release "$j" && echo "$(date '+%F %T') $j: Dependency=$DEP, released"
  else
    echo "$(date '+%F %T') $j: not pending, left alone"
  fi
done
