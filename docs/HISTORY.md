# Consolidated experiment history

This repository brings the edited Go2 trials together while preserving their
original Git history. The source repository previously named
`isaac-wild-go-trial2-` is the canonical repository.

| Branch | Preserved role |
|---|---|
| `main` | Documented tactile implementation derived from `15d7fbb` |
| `history/tactile-implementation` | Unmodified implementation checkpoint |
| `history/documentation-pass` | December 2025 trial2 main, `406dafb` |
| `history/earlier-trial` | Earlier trial main, `a064e23` |
| `history/constructor-fix` | Isolated constructor backup from the earlier trial |

The earlier trial and untouched upstream fork are retained as private archived
repositories after consolidation. They are not additional public portfolio entries.
The distinct implementation and setup work survives in branches here.

## Public-copy cleanup

Machine `.DS_Store` files and the redundant `slam.py.backup` copy were removed
from the current tree; Git history retains them. A mistakenly tracked downloaded
HTML file named `view?usp=sharing` was removed because it is unrelated to the
implementation and prevents normal Windows checkout. Native code history is retained.
