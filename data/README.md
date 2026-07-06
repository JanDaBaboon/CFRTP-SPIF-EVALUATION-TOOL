# data/

Raw STL / PLY / ASC scan files and reference CAD models go here.

**These files are NOT committed to git** — see `.gitignore`. Scanner STLs
are tens of megabytes each, which would bloat the repo and slow every
clone forever.

Suggested local layout (none of this gets pushed):

```
data/
├── cad/
│   └── my_part.stl                  # toolpath-generation CAD
└── scans/
    ├── 2026-01-15_run01_sprayed.ply
    ├── 2026-01-16_run02_sprayed.ply
    └── ...
```

Naming convention for scans: `YYYY-MM-DD_<run-id>_<notes>.<ext>`.

If you need to share a specific scan with someone else, upload it to a
shared drive and link it from the run's `results/` folder, rather than
committing the file itself.
