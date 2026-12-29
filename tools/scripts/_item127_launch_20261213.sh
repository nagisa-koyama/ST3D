#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 127: the four rows P_L / L_L x seeds 666 / 667, 1 GPU x 6 (layout decided by the paper
# session's user, relayed 2026-12-13), each followed by its AdaBN scoring (afterany). GPU jobs: THIS session's user approves.
# Refuses while a config holds a PENDING hash. With <checks job>, the rows wait afterok on it; without, the checks output must
# already read fail=0. DRY=1 prints the commands only.
# Usage: [ONLY=p|l] bash scripts/_item127_launch_20261213.sh [<checks job>] (ONLY: one row kind, for the 20-job cap; a row
# already listed in rows.txt is refused). Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
CHK=${1:-}
OUT=/home/koyama/data/item127
P=cfgs/da-ieee-access/centerpoint-ringpattern-v2-lyft2nuscenes.yaml
L=cfgs/da-ieee-access/centerpoint-global-recount-latcount-v2-lyft2nuscenes.yaml
/usr/bin/grep -q PENDING $P $L && { echo "the configs still hold PENDING hashes" >&2; exit 2; }
DEP=""
if [ -n "$CHK" ]; then DEP="--dependency=afterok:$CHK --kill-on-invalid-dep=yes"
else /usr/bin/grep -q '^=== item127 checks done, fail=0' logs/output_*_i127chk.txt 2>/dev/null || { echo "no passed checks output" >&2; exit 3; }; fi
H="Item 127 (T05 §5 item 127; the paper session's request, its user's approval and layout 1 GPU x 6 relayed; this session's user approved the GPU jobs)"
jid() { sed -n 's/^submitted job \([0-9]*\):.*/\1/p'; }
run() { if [ "${DRY:-0}" = 1 ]; then printf '%q ' "$@" >&2; echo >&2; echo "submitted job 0: dry"; else "$@" < /dev/null; fi; }
mkdir -p $OUT
for R in ${ONLY:-p l}; do
  case $R in
    p) CFG=$P; W="P_L, L->N's METHOD row by the selection rule fixed before any result: Lyft both platforms (18,900 TRAIN frames) thinned to nuScenes' HDL-32E lattice (RING_PATTERN on recovery-v2 rings; Lyft-64 limited to HDL-32E's view), source-only, 25781's recipe";;
    l) CFG=$L; W="L_L, the equal-density control of P_L (h^eq): per platform random per-bin thinning to P_L's in-grid count of the same platform, then the recount; Lyft-64 also RING_FOV_CUT; 25781's recipe";;
  esac
  for S in 666 667; do
    [ "${DRY:-0}" = 1 ] || { /usr/bin/grep -q "^$R $S row" $OUT/rows.txt 2>/dev/null && { echo "$R $S already submitted" >&2; exit 1; }; }
    J=$(WANDB_NOTES="$H: $W. Seed $S, 30 epochs, 94,500 steps, 1 GPU x 6. Reading fixed: method value = P_L two-seed mean as trained; D_lat = P_L - L_L (2-AP bar); beside 38277/38278 34.59, GBlobs 31.19. Legal: source data, HDL-32E published spec, nuScenes TRAIN azimuth step." \
      run scripts/submit.sh $DEP --gres=gpu:1 --cpus-per-task=6 --mem=96G --time=20:00:00 --exclude='node[01-03]' \
      --job-name=i127$R$S scripts/run_sourceonly_2gpu.sh $CFG 20261213_item127 i127_${R}_s$S --seed $S | jid)
    E=$(WANDB_NOTES="$H: row $J ($R, seed $S) at epoch 30 under test-time AdaBN (1,000 nuScenes TRAIN frames), beside its as-trained value" \
      run scripts/submit.sh --dependency=afterany:$J --kill-on-invalid-dep=yes --partition=a6000_ada,a6000 --exclude='node[01-03]' \
      --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=01:30:00 --job-name=i127a$R$S --output=logs/output_%j_%x.txt \
      --error=logs/error_%j_%x.txt --wrap="bash scripts/_item127_adabn_20261213.sh $J $CFG ${R}_s$S" | jid)
    echo "$R $S row $J adabn $E" | tee -a "$([ "${DRY:-0}" = 1 ] && echo /dev/null || echo $OUT/rows.txt)"
  done
done
exit 0
