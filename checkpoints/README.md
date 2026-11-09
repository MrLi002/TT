Put these externally supplied weights here:

- ETAP_v1_cvpr25.pth (ETAP, ten-channel event stack, window 8)
- movi_f_raft_patch_4_alpha.pth (DOT trajectory-initialized refinement, stride 4)
- raft-things.pth (optional RAFT teacher; unnecessary for configs/no_flow.yaml)

Use `python scripts/download_weights.py --models etap dot` for the first two.
RAFT models: https://github.com/princeton-vl/RAFT, download_models.sh / official model folder.
The archive intentionally contains source, not pretrained or newly trained weight binaries.

Fixed-bins revision: original ETAP weights initialize `configs/tracker_etap.yaml` only.
Fine-tune on time-voxel inputs and export to `runs/etap_voxel/tracker_weights.pth` before default VFI training.
`unadapted_etap_init.yaml` is a structural initialization diagnostic, not an adapted checkpoint.
