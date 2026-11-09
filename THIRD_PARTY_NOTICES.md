# Third-party sources and attribution

This is an independent research implementation, not an official release of TimeTracker.
Original integration code is covered by the root LICENSE. The following bundled files
retain their original licenses and copyright notices:

| Local path | Upstream | License |
|---|---|---|
| `tt/vendor/etap/` | https://github.com/tub-rip/ETAP | CC BY-NC 4.0; includes original Meta/Friedhelm Hamann notices |
| `tt/vendor/dot/` | https://github.com/16lemoing/dot | MIT; `raft_utils/` also carries the RAFT BSD-3-Clause notice |
| `tt/vendor/raft/` | https://github.com/princeton-vl/RAFT | BSD-3-Clause |
| `extensions/alt_cuda_corr/` | https://github.com/princeton-vl/RAFT/tree/master/alt_cuda_corr | BSD-3-Clause; see `tt/vendor/raft/LICENSE` |

ETAP sources make the bundled ETAP component subject to noncommercial terms.
Downloaded weights retain their own upstream terms. No TimeLens, QVI, CBMNet,
TimeLens-XL, or GPL ESIM source is bundled. The optional ESIM script calls an
independently installed upstream package.

Source packaging changes: RAFT's absolute imports now reference `tt.vendor.raft`;
namespace initialization files are added; trailing newlines may be normalized.
Algorithms and parameter names of bundled DOT/ETAP/RAFT networks are otherwise
preserved. Alternative correlation, invalid-proxy gating, and pipeline changes
live in original integration modules, not in hidden modifications to those sources.
See `THIRD_PARTY_MANIFEST.json` for upstream file blob hashes and local SHA256.

Please cite TimeTracker, ETAP, DOT, RAFT and CoTracker as applicable to your experiments.

Fixed-bins event reading/voxelization independently implements the published TimeLens formula,
referencing https://github.com/uzh-rpg/rpg_timelens/blob/main/timelens/common/event.py and
https://github.com/uzh-rpg/rpg_timelens/blob/main/timelens/common/representation.py.
No TimeLens source file is bundled. Numeric comparison fixtures and reference hashes are recorded
in docs/timelens_reference_validation.json and docs/FIXED_BINS.md.
