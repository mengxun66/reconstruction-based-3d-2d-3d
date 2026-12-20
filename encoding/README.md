# Encoding

Files to be placed here:

- Grasshopper definition for meshing the reference massing models and framing each case on the 512 × 512 grid (case-specific uniform plan scale).
- `ProjectBands.cs`: vertical ray casting through pixel centres, returning for each pixel the highest solid elevation within each height band (float32, 512 × 512 × 3).
- Python script that quantizes the band heights into channel values with Eq. (1) and writes the D2 images.

The encoding used in the initial submission (`v1.0-initial-submission`) mapped distances differently and is superseded.
