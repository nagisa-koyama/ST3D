#!/usr/bin/env bash
# experiments_md 20261003_05 §5 item 163, second part (UADA3D N->K and L->N, LiDAR Distillation W->N stages 1 and 2): before the second
# seeds, today's loaders against the code each first seed trained with. CPU job, no W&B. analysis/loader_identity.py on 40 strided training
# samples per block, equal random state, every array compared as stored. Old pcdet trees: /home/koyama/data/item163/code_<sha> (git archive,
# today's compiled extensions). Exit 1 if any block differs, so the trainings wait on it with afterok. Do not edit while a job runs it.
set -u
cd /home/koyama/code/ST3D/tools
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
O=/home/koyama/data/item163; D=cfgs/da-ieee-access
PY="singularity exec --bind /home/koyama/data/:/storage --bind /home/koyama/data:/home/koyama/data --bind /home/koyama/code/ST3D:/root/ST3D /home/koyama/code/singularity/st3d_cuda12_ubuntu2404.sif python3"
one() {  # <name> <sha> <config> <block>
  local rc=0
  $PY analysis/loader_identity.py dump $O/code_$2 $3 $4 40 $O/dump_$1_$2.npz || rc=1
  $PY analysis/loader_identity.py dump HEAD $3 $4 40 $O/dump_$1_HEAD.npz || rc=1
  [ $rc = 0 ] && { $PY analysis/loader_identity.py compare $O/dump_$1_$2.npz $O/dump_$1_HEAD.npz || rc=1; }
  echo "BLOCK $1 at $2: rc $rc"; return $rc
}
echo "=== item163 drift check on $(hostname), ST3D $(git log -1 --format=%h), job ${SLURM_JOB_ID:-none} ($(date '+%F %T'))"
P=()
for S in "uN2K_source ace4aa8 $D/centerpoint-uada3d-nuscenes2kitti.yaml DATA_CONFIG" "uN2K_target ace4aa8 $D/centerpoint-uada3d-nuscenes2kitti.yaml DATA_CONFIG_TAR" \
         "uL2N_source 3ccac40 $D/centerpoint-uada3d-lyft2nuscenes.yaml DATA_CONFIG" "uL2N_target 3ccac40 $D/centerpoint-uada3d-lyft2nuscenes.yaml DATA_CONFIG_TAR" \
         "ld1_source b3c3eec $D/centerpoint-distill-waymo2nuscenes.yaml DATA_CONFIG" "ld2_source ff9a1bd $D/centerpoint-distill-stage2-waymo2nuscenes.yaml DATA_CONFIG"; do
  one $S > $O/drift_${S%% *}.log 2>&1 & P+=($!)
done
F=0; for p in "${P[@]}"; do wait $p || F=$((F + 1)); done
/usr/bin/grep -hE "^(compare|RESULT|BLOCK|dumped|pcdet from)|Error" $O/drift_*.log
echo "=== item163 drift check: $F of ${#P[@]} blocks failed ($(date '+%F %T'))"
exit $((F > 0))
