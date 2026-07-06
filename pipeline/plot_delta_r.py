"""Plot ΔR across cross-sections from a results JSON."""
import json, sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

results = json.load(open(sys.argv[1]))
xs = results["radius_cross_sections"]
z = [s["z_level_mm"] for s in xs]
dr = [s["delta_r_mm"] for s in xs]

fig, ax = plt.subplots(figsize=(7, 4.5))
colors = ["#C44E52" if v > 0 else "#4C72B0" for v in dr]
ax.barh(z, dr, color=colors, edgecolor="white", height=0.9)
ax.axvline(0, color="black", lw=1)
ax.set_xlabel("ΔR  =  scan radius − CAD radius  (mm)")
ax.set_ylabel("Z height (mm)")
ax.set_title(f"Radial deviation by cross-section  [{results['run_id']}]")
ax.grid(True, alpha=0.3, axis="x")
for zi, dri in zip(z, dr):
    ax.text(dri + (0.02 if dri > 0 else -0.02), zi,
            f"{dri:+.2f}", va="center",
            ha="left" if dri > 0 else "right", fontsize=9)
fig.tight_layout()
out = Path(sys.argv[1]).parent / f"{results['run_id']}_delta_r.png"
fig.savefig(out, dpi=150)
print(f"Saved: {out}")
