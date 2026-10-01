# Grouped V2 Source Provenance Observation

## Scope

This observation records the outcome of the source-group rebuild investigation for the merged six-class YOLO PCB defect dataset. It supplements the earlier structural and cross-split leakage audit; it does not replace the immutable merged dataset (`v1`).

## Confirmed Grouping Rules

| Dataset source | Images | Grouping rule | Status |
|---|---:|---|---|
| HRIPCB original images | 693 | `hripcb_board_<board_id>` | Confirmed |
| HRIPCB rotated images | 693 | Map `hripcb_rot_<board_id>_*` to `hripcb_board_<board_id>` | Confirmed |
| TDD-PCB | 2,664 | `tddpcb_light_board_<board_id>` | Confirmed |
| **Known-source subset** | **4,050** | HRIPCB plus TDD-PCB rules above | Suitable for a strict interim grouped experiment |

The HRIPCB rotation rule reduced unresolved records from 6,759 to 6,066. Exact duplicate TDD-PCB clusters have consistent class counts and are contained by the `tddpcb_light_board_<board_id>` grouping rule.

## Original Archive Inspection

| Archive | Finding | Grouping implication |
|---|---|---|
| `DeepPCB.v5i.yolo26.zip` | The exported filenames retain a stable leading numeric identifier before the Roboflow split and hash suffix, such as `00041011_test_jpg.rf.<hash>.jpg`. | The number can identify an original DeepPCB image and keep its exported variants together. It does not establish that different image IDs depict different physical PCB boards. |
| `DSPCBSD.zip` | The archive contains unique image names such as `0003759.jpg`, `S_12084169.jpg`, `Y_001399.jpg`, and `E_003501.jpg`. No repeated base identifiers occur across its original train and validation folders. | A filename identifies one source image only. The available naming convention does not identify a physical PCB board or template group. |

## Similarity Audit Result

The DeepPCB/DSPCBSD perceptual-hash audit produced 1,038 candidate pairs: 1,022 for DSPCBSD and 16 for DeepPCB. These are not approved grouping evidence.

Review sheets show that many DSPCBSD candidates are visually similar isolated defect crops on near-uniform dark backgrounds. Perceptual hashing is therefore matching crop appearance, defect shape, and background rather than reliably identifying a shared PCB board. No candidate pair should be added to `MANUAL_GROUP_OVERRIDES` without independent source provenance.

## Decision

Do not build a full 10,116-image grouped `v2` dataset yet. The 6,066 DeepPCB and DSPCBSD records remain unresolved at the physical-board/template level.

The current data supports two distinct uses:

| Dataset version | Permitted use | Limitation |
|---|---|---|
| Full merged `v1` | Development experiments and architecture comparisons | Validation and test metrics may be optimistic because source-board independence is unverified. |
| HRIPCB plus TDD-PCB strict subset | Interim grouped-split benchmark | Smaller dataset with a different source and class distribution than the full merged dataset. |

Keep `ALLOW_UNREVIEWED_FALLBACK = False`. Do not infer DeepPCB/DSPCBSD board groups from pHash candidates or individual filename IDs alone.

## Next Steps

1. Preserve `v1`, its manifests, and all audit outputs unchanged.
2. Optionally create a grouped interim experiment using the 4,050 HRIPCB and TDD-PCB images.
3. Locate original board/template metadata, acquisition records, or preprocessing code for DeepPCB and DSPCBSD before attempting a full grouped rebuild.
4. If the metadata cannot be recovered, build a future controlled dataset that records a board or acquisition-group ID before train/validation/test splitting.

## Evidence Artifacts

- `source_group_manifest (1).csv`: confirms 4,050 images with reviewed HRIPCB/TDD-PCB grouping rules and 6,066 unresolved DeepPCB/DSPCBSD records.
- `unresolved_source_groups (1).csv`: lists the remaining 1,500 DeepPCB and 4,566 DSPCBSD records.
- `deep-dspcbsd-similarity-audit.zip`: contains the pHash index, 1,038 candidate pairs, and visual review sheets.
- `DeepPCB.v5i.yolo26.zip` and `DSPCBSD.zip`: original archive filename conventions inspected for source-group evidence.
