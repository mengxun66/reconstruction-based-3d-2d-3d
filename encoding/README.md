# Encoding

Programs that turn a framed reference massing model into the stratified RGB image (D2) and the grayscale baseline image (Section 3.3, Eq. 1).

| Step | File | Runs in |
|---|---|---|
| 1. Export framed, height-calibrated triangle meshes | `rhino_export_meshes.py`, `mesh_definition.gh`, `config_example.json` | Rhino 7 with Grasshopper (IronPython) |
| 2. Vertical ray casting per band | `ProjectBands.cs` | .NET (any C# compiler) |
| 3. Quantization to 8-bit channels | `quantize.py` | Python 3 with NumPy and Pillow |

**1. Mesh export.** Each reference model contains a saved 512 × 512 frame in plan; the case-specific planar normalization was applied when the model was placed in it, so one model unit is one pixel. The massing objects inside the frame are meshed with the Mesh Brep component of `mesh_definition.gh` (Rhino render-mesh fallback for Breps it cannot mesh). Heights are calibrated vertically: the ground datum is the Z of the frame, and one model Z unit equals MaxH / (highest model Z − datum) metres, where MaxH is the recorded maximum height of the case. Coordinates are written in pixels (x to the right, y downwards from the +Y edge) and metres. Only the meshing branch of `mesh_definition.gh` is used by the script; the definition also holds the grayscale branch used to sample the development-set grayscale images.

**2. Ray casting.** `ProjectBands` casts a vertical ray through every pixel centre, pairs entry and exit crossings of each object, and records for each pixel and band the highest solid point within the band, as height above the band base (float32, 512 × 512 × 3). An empty lower band beneath an occupied upper band (for example a raised volume or bridge) stays 0.

```
csc ProjectBands.cs            (or: mcs ProjectBands.cs)
ProjectBands.exe CASE.bin CASE.f32
```

**3. Quantization.** `quantize.py` writes the RGB image with C_k = round(255 · h_k / ΔH) and, optionally, the grayscale image with V = round(255 · z_roof / H₃):

```
python quantize.py CASE.f32 --band 8 --rgb CASE.png --gray CASE_gray.png
```

Band widths ΔH: 8 m for low-rise cases (bands 0–8, 8–16, 16–24 m), 20 m for high-rise cases (0–20, 20–40, 40–60 m). The development-set grayscale images were sampled from the same meshes with a top-down Grasshopper ray and the same formula; the held-out grayscale images were computed from the band heights with `quantize.py`. Recomputing the grayscale image from a released RGB image reproduces every held-out grayscale image exactly.

The reference 3D models and the unquantized band heights are not redistributed (see the main README), so these programs document the procedure and can be run on other massing models framed in the same way. The encoding of the initial submission (`v1.0-initial-submission`) mapped heights differently and is superseded.
