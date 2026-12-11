# Contribution record

## Baseline and attribution

Upstream: [Charlescai123/isaac-wild-go2](https://github.com/Charlescai123/isaac-wild-go2).
The shared base used for this audit is `dc303aeb` (upstream resource update).
Project-specific commits use the authors `jasmehsoccer` and `Jasmeh Singh`.
The consolidated main implementation is based on `15d7fbb` from
`backup-working-version`; it is not a rewrite of the upstream framework.

## Evidence of work

| Commit | Work shown in the change |
|---|---|
| `5ab5bfd` | Initial tactile hooks, configuration/reward changes, recording and design note |
| `090ef8a` | Subsequent tactile environment/coordinator integration |
| `c6d4d3b` | Restore Python source previously omitted by ignore rules |
| `de3eba1` | Add tactile sensor, adaptive gait generator and tactile configuration |
| `45d2890` | Correct gait-generator tensor dimensions |
| `402fb50` | Disable recording in headless mode to address reported GPU faults |
| `6c03142` | Revise observation dimensions to match the implementation |
| `e230446`, `ecb204f`, `03faeb5` | Singular camera-view handling and map fallbacks |
| `4716037`, `da4c2b7`, `460682b` | Reward attribute, syntax and velocity-property corrections |
| `2f2eb9e`, `1636d4e` | Convert tensor/logging statistics to compatible numeric values |
| `f897d66`, `15d7fbb` | Reduce debug output and correct motor conditional syntax |

These are code changes and reported debugging steps. Commit messages are not
independent test results. The tactile estimates use modeled/heuristic quantities;
the code does not demonstrate physical friction identification or eight-material
classification accuracy. Adaptive parameter code is not proof of improved gait.

## Audit artifacts

- [Authored commit log](authored-commits.txt) lists retained implementation history.
- [Baseline diff](baseline-diff.txt) lists files changed relative to the common base.
- [Validation](VALIDATION.md) records checks performed during publication.

The older proposal and README are archived for process traceability. Their broad
claims and example outputs are not promoted to current measured results.
