#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 98: a Pandar64 row of the x4 IA-SSD grid (training job $1, row $2 = P / L / C1, seed 666,
# 1 GPU x 6) scored on Pandar64 val over 360 deg at epoch 115, as its oracle 38487 is gated: ONE scoring, then rule A of its
# result.pkl (analysis/pandaset_eval_protocols.py, device 0 = Pandar64, cone false). The scoring config is
# cfgs/da-ieee-access-analysis/item98/iassd-x4-pb-evalonly-on-pandar64.yaml (= the x4 Pandar64 oracle 38487's config: its eval
# block, Pandar64 val at rule PB's 114,688, and its MODEL). The rows' own in-run evaluation is on nuScenes val (their
# DATA_CONFIG_TAR, where C1 / L measure their density target), so the cell needs this scoring. Tag
# i98_P64_<row>_x4_s666_<job>, extra tag 20261206_i98. Writes /home/koyama/data/item98/item98_P64_<row>.{json,txt} (the
# pandaset_rule_a_of_jobs.sh format) and item98_P64_<row>_scoring.json (which job scored, tag, checkpoint, result.pkl); then
# analysis/item98_pandaset_row_read.py P64 <row> <job> 38487 reads O - row.
# Row O re-scores the ORACLE (38487 O) only if its in-run epoch-115 evaluation did not finish: same config, tag and output,
# run as its own 1-GPU job; then analysis/item98_pandaset_row_read.py P64 O 38487 38487 /home/koyama/data/item98 reads the
# gate. The script refuses to write over a non-empty item98_P64_<row>.txt (FORCE=1 overrides), so an in-run O value and a
# re-scored one never mix.
# Usage (from ST3D/tools, inside a 1-GPU allocation):  bash scripts/_item98_pandar64_scorings_20261207.sh <train job> <row>
# SEED=667 OUT_DIR=/home/koyama/data/item118 (item 118; defaults 666 and /home/koyama/data/item98): the training seed in the
# tag, and where the rule-A files go.
# Do not edit while a job runs it. ANALYSIS: target labels score only.
set -u
SEED=${SEED:-666}
cd /home/koyama/code/ST3D/tools
J=${1:?usage: _item98_pandar64_scorings_20261207.sh <train job> <row>}
ROW=${2:?usage: _item98_pandar64_scorings_20261207.sh <train job> <row>}
CFG=cfgs/da-ieee-access-analysis/item98/iassd-x4-pb-evalonly-on-pandar64.yaml
D=${OUT_DIR:-/home/koyama/data/item98}
mkdir -p "$D"
if [ -s "$D/item98_P64_${ROW}.txt" ] && [ "${FORCE:-0}" != 1 ]; then
  echo "item98: $D/item98_P64_${ROW}.txt exists; not scoring again (FORCE=1 overrides)" >&2; exit 3
fi
C=$(bash analysis/ckpt_of_job.sh "$J" 115) || { echo "item98: no epoch-115 checkpoint for $J" >&2; exit 1; }
tag=i98_P64_${ROW}_x4_s${SEED}_${J}
echo "=== item98 $tag (train job $J, epoch 115, $C) ($(date '+%F %T')) ==="
WANDB_NOTES="Item 98 (T05 §5 item 98), ANALYSIS, eval only: the x4 IA-SSD Pandar64 row $ROW, training job $J (seed $SEED, 1 GPU x 6, rule PB) scored on Pandar64 val over 360 deg; rule A on CPU after it." \
  bash analysis/eval_checkpoint.sh "$CFG" "$C" "$tag" 20261206_i98 < /dev/null
s=$?; echo "exit $s"; [ $s -eq 0 ] || exit $s
PKL=/home/koyama/code/ST3D/output/da-ieee-access-analysis/item98/iassd-x4-pb-evalonly-on-pandar64/20261206_i98/eval/epoch_115/val/$tag/result.pkl
[ -f "$PKL" ] || { echo "item98: the scoring wrote no $PKL" >&2; exit 1; }
JSON=$D/item98_P64_${ROW}.json
printf '[\n["P64_%s (job %s)", "%s", 0, false]\n]\n' "$ROW" "$J" "$PKL" > "$JSON"
printf '{"train_job": "%s", "scoring_job": "%s", "tag": "%s", "cfg": "%s", "ckpt": "%s", "pkl": "%s"}\n' \
  "$J" "${SLURM_JOB_ID:-}" "$tag" "$CFG" "$C" "$PKL" > "$D/item98_P64_${ROW}_scoring.json"
singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/code/ST3D:/root/ST3D \
  /home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif \
  python3 analysis/pandaset_eval_protocols.py --rows_json "$JSON" --protocols as_scored rule_A > "$D/item98_P64_${ROW}.txt"
s=$?
echo "=== item98 Pandar64 scoring of $ROW done: exit $s, $D/item98_P64_${ROW}.txt ($(date '+%F %T')) ==="
exit $s
