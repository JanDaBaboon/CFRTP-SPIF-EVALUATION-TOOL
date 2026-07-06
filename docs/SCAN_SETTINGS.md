# Einstar Rockit + EXStar Hub settings

These are the settings used for the first real CFRTP test scan
(2026-04-27). Update this file when settings change so we have a
written record alongside the code.

## Scanner setup

- **Markers**: 8 reflective markers in two concentric rings around the
  specimen for stable spatial tracking.
- **Mode**: Object Mode (gives the cleanest small-part captures).
- **Resolution**: 0.05 mm.
- **HDR**: enabled (helps with the dark CFRTP surface, though spray is
  still needed for clean data).
- **Connection**: wired USB connection. The wireless mode did not work
  out of the box.

## Required PC spec (for reference)

- GPU: GeForce RTX series, minimum RTX 3060 with CUDA. Workstation cards
  (RTX PRO 2000) are **not** supported by the Einstar software.
- RAM: 16 GB is sufficient in practice for our scan sizes (the official
  spec asks for 32 GB).

## EXStar Hub mesh settings

- Mesh type: **Unwatertight**
- Filter: **Standard**
- Smoothing: **Standard** (was the lowest available; "None" was not
  offered in this software version)
- Fill Small Hole: **on**, perimeter **10**
- Marker Hole Filling: **on**
- Remove Spike: **on**
- Override recommended parameters: **on** (so my smoothing setting was
  actually used instead of the recommended one)

## After meshing

- Ran **Auto Hole Filling** to close dropout regions caused by the dark
  CFRTP scattering the laser.
- Exported as **STL**.

## Notes

- Without AESUB spray, the bare CFRTP surface gives very noisy returns.
  Test results showed ~84% of points outside the scanner's ±0.25 mm
  accuracy spec. Spray is required for all specimens.
