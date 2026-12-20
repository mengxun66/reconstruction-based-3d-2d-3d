# -*- coding: utf-8 -*-
"""Export the framed, height-calibrated massing meshes of each case for ProjectBands (Rhino 7, IronPython).

Run inside Rhino 7 with Grasshopper:  _-RunPythonScript rhino_export_meshes.py
The script reads the configuration file named by the environment variable FOAR_ENCODING_CONFIG
(JSON, see config_example.json) and writes, for every case, <case>.bin (input of ProjectBands) and
<case>.json (frame, calibration and meshing notes) to the configured output folder.

Method (Section 3.3 of the manuscript):
  - Framing: each source model contains a saved 512 x 512 planar frame (a closed rectangular curve and
    the matching 513 x 513 grid mesh). The case-specific planar normalization was applied when the
    model was placed in this frame, so one model unit in plan corresponds to one pixel.
  - Geometry: Breps, extrusions and meshes on the massing layer that lie in the frame are used.
  - Meshing: each Brep is meshed with the Mesh Brep component of the Grasshopper definition
    (component GUID MESH_BREP_ID); Breps that the component cannot mesh are meshed face by face with
    Rhino's QualityRenderMesh settings, and degenerate faces are removed.
  - Vertical calibration: the ground datum is the Z of the frame; one model Z unit equals
    MaxH(D1) / (highest model Z - datum) metres, where MaxH(D1) is the recorded maximum height of the case.
  - Output coordinates: x = (X - xmin) * 512 / width and y = (ymax - Y) * 512 / height in pixels
    (first image row at the +Y edge), z in metres above ground.

Binary format of <case>.bin (little-endian): float64 band width (8 or 20 m), int32 object count;
per object: int32 vertex count, int32 triangle count, int32 closed flag, vertices as float64 x, y, z,
triangles as int32 vertex indices.

The reference 3D models are not redistributed; this script documents the procedure.
"""

import io
import json
import os
import struct
import traceback

import clr
import Rhino
import rhinoscriptsyntax as rs
from Rhino.Geometry import Brep, Curve, Extrusion, Mesh, MeshingParameters, Vector3d
from System import Environment, Guid

SIZE = 512
BREP_ID = "c424a958-dcda-4c63-8d3d-779a134bd871"       # Brep input parameter of the GH definition
MESH_BREP_ID = "35880f22-01b2-4cc5-8727-abb974149b1c"  # Mesh Brep component
RAY_ID = "06fb4a14-85bc-4f09-88b3-bbab768e042a"        # ray component kept only to anchor the branch


def coordinates(point):
    return (point.X, point.Y, point.Z)


def corners(box):
    x0, y0, z = coordinates(box.Min)
    x1, y1, _ = coordinates(box.Max)
    return ((x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z))


def exact_frame(curve):
    if not isinstance(curve, Curve):
        raise ValueError("The selected frame is not a curve.")
    ok, line = curve.TryGetPolyline()
    bounds = curve.GetBoundingBox(True)
    if (not ok or not curve.IsClosed or line.Count != 5
            or abs(bounds.Max.Z - bounds.Min.Z) > 0.00001
            or set(coordinates(line[i]) for i in range(4)) != set(corners(bounds))):
        raise ValueError("The saved frame is not a planar XY rectangle.")
    return bounds


def read_frame(model, grid_id, curve_id=None, split_curve_ids=()):
    """Return the bounding box of the saved 512 x 512 frame, checked against its grid and edge curves."""
    grid = model.Objects.FindId(Guid(grid_id)).Geometry
    if not isinstance(grid, Mesh) or grid.Vertices.Count != (SIZE + 1) ** 2:
        raise ValueError("The saved frame grid was not found.")
    bounds = grid.GetBoundingBox(True)
    indices = (0, SIZE, SIZE * (SIZE + 1), (SIZE + 1) ** 2 - 1)
    if set(coordinates(grid.Vertices[i]) for i in indices) != set(corners(bounds)):
        raise ValueError("The frame grid does not define the expected four corners.")
    if curve_id:
        curve_bounds = exact_frame(model.Objects.FindId(Guid(curve_id)).Geometry)
        if corners(bounds) != corners(curve_bounds):
            raise ValueError("The frame curve and the frame grid have different corners.")
        bounds = curve_bounds
    if split_curve_ids:
        box = corners(bounds)
        expected = set(frozenset((a, b)) for a, b in zip(box, box[1:] + box[:1]))
        actual = set()
        for ident in split_curve_ids:
            ok, line = model.Objects.FindId(Guid(ident)).Geometry.TryGetPolyline()
            if not ok or line.Count != 2:
                raise ValueError("A frame edge is not a straight segment.")
            actual.add(frozenset(coordinates(p) for p in line))
        if actual != expected:
            raise ValueError("The saved frame edges do not match the frame grid.")
    if (bounds.Max.X - bounds.Min.X, bounds.Max.Y - bounds.Min.Y) != (SIZE, SIZE):
        raise ValueError("The frame is not 512 by 512 model units.")
    return bounds


def select_geometry(model, layer_names):
    """Breps, extrusions and meshes with vertical extent on the massing layer(s), inside the study canvas."""
    layers = set(layer.Index for layer in model.AllLayers if layer.Name in layer_names)
    geometry = []
    margin = SIZE / 2.0   # skip distant or full-scale work copies kept in some files
    for obj in model.Objects:
        attr = obj.Attributes
        if attr.LayerIndex not in layers or attr.IsInstanceDefinitionObject:
            continue
        shape = obj.Geometry
        if not isinstance(shape, (Brep, Extrusion, Mesh)):
            continue
        box = shape.GetBoundingBox(True)
        if not box.IsValid or box.Max.Z - box.Min.Z <= 0.001:
            continue
        if box.Max.X <= 0 or box.Min.X >= SIZE or box.Max.Y <= 0 or box.Min.Y >= SIZE:
            continue
        if (min(box.Min.X, box.Min.Y) < -margin or max(box.Max.X, box.Max.Y) > SIZE + margin
                or max(box.Max.X - box.Min.X, box.Max.Y - box.Min.Y) > SIZE + margin):
            continue
        geometry.append((str(attr.ObjectId), shape, box))
    if not geometry:
        raise ValueError("No 3D geometry on the massing layer inside the study canvas.")
    return geometry


def clean_mesh(mesh):
    if mesh.IsValid and mesh.Faces.Count:
        return mesh, 0
    repaired = mesh.DuplicateMesh()
    removed = repaired.Faces.CullDegenerateFaces()
    repaired.Vertices.CullUnused()
    repaired.Compact()
    if not repaired.IsValid or not repaired.Faces.Count:
        raise RuntimeError("Invalid mesh after removing degenerate faces.")
    return repaired, removed


class GrasshopperMesher(object):
    """Mesh Breps with the Mesh Brep component (and its settings) of the Grasshopper definition."""

    def __init__(self, path):
        if rs.GetPlugInObject("Grasshopper") is None:
            raise RuntimeError("Grasshopper could not be loaded.")
        clr.AddReference("Grasshopper")
        from Grasshopper.Kernel import GH_Document, GH_DocumentIO, GH_ObjectEventType, GH_RuntimeMessageLevel, GH_SolutionMode
        from Grasshopper.Kernel.Data import GH_Path
        from Grasshopper.Kernel.Types import GH_Vector
        from System import Array
        if not GH_Document.EnableSolutions:
            raise RuntimeError("The Grasshopper solver is disabled.")
        self.error_level = GH_RuntimeMessageLevel.Error
        self.mode = GH_SolutionMode.Silent
        self.path = GH_Path(0)
        self.persistent_change = GH_ObjectEventType.PersistentData
        io_ = GH_DocumentIO()
        if not io_.Open(path):
            raise RuntimeError("Cannot open the Grasshopper definition.")
        self.doc = io_.Document
        self.breps = self.doc.FindObject(Guid(BREP_ID), False)
        self.mesher = self.doc.FindObject(Guid(MESH_BREP_ID), False)
        self.ray = self.doc.FindObject(Guid(RAY_ID), False)
        if self.breps is None or self.mesher is None or self.ray is None:
            self.doc.Dispose()
            raise RuntimeError("The meshing branch was not found in the Grasshopper definition.")
        keep = {Guid(BREP_ID), Guid(MESH_BREP_ID), Guid(RAY_ID)}
        for param in self.ray.Params.Input:
            param.RemoveAllSources()
        for obj in list(self.doc.Objects):
            if obj.InstanceGuid not in keep:
                self.doc.RemoveObject(obj, False)
        self.replace_input(self.ray.Params.Input[2], Array[GH_Vector]([GH_Vector(Vector3d(0, 0, -1))]))
        self.doc.Enabled = True

    def close(self):
        self.doc.Dispose()

    def replace_input(self, param, values):
        param.PersistentData.Clear()
        param.PersistentData.AppendRange(values, self.path)
        param.OnObjectChanged(self.persistent_change)
        param.ExpireSolution(False)

    def mesh(self, shape):
        """Return the triangulated mesh of one object and notes on any repair."""
        from Grasshopper.Kernel.Types import GH_Brep
        from System.Collections.Generic import List
        self.ray.Locked = True
        notes = []
        combined = Mesh()
        if isinstance(shape, Mesh):
            combined.Append(shape)
        else:
            solids = List[GH_Brep]()
            solids.Add(GH_Brep(shape.ToBrep() if isinstance(shape, Extrusion) else shape))
            self.replace_input(self.breps, solids)
            self.doc.NewSolution(False, self.mode)
            errors = list(self.mesher.RuntimeMessages(self.error_level))
            if errors:
                raise RuntimeError("Mesh Brep: " + "; ".join(errors))
            items = list(self.mesher.Params.Output[0].VolatileData.AllData(False))
            if len(items) != 1:
                raise RuntimeError("Grasshopper Brep and mesh counts do not match.")
            if items[0] is None or items[0].Value is None:
                brep = solids[0].Value
                parts = Mesh.CreateFromBrep(brep, MeshingParameters.QualityRenderMesh)
                if not parts or len(parts) != brep.Faces.Count:
                    raise RuntimeError("Rhino could not mesh every face of the Brep.")
                notes.append("Rhino meshed all {0} faces".format(len(parts)))
            else:
                parts = (items[0].Value,)
            for part in parts:
                valid, removed = clean_mesh(part)
                if removed:
                    notes.append("removed {0} degenerate faces".format(removed))
                combined.Append(valid)
        combined.Faces.ConvertQuadsToTriangles()
        combined.Compact()
        if not combined.IsValid or combined.Faces.Count == 0:
            raise RuntimeError("Invalid mesh.")
        return combined, notes


def export_case(job, settings, mesher):
    """Write <case>.bin and <case>.json for one case."""
    model = Rhino.FileIO.File3dm.Read(os.path.join(settings["models_dir"], job["model"]))
    try:
        frame = read_frame(model, job["grid_id"], job.get("frame_id"), job.get("split_curve_ids", ()))
        shapes = select_geometry(model, job.get("layers", settings["layers"]))
        datum = frame.Min.Z
        model_top = max(box.Max.Z for _, _, box in shapes)
        if model_top <= datum:
            raise ValueError("The model is not above the ground datum of its frame.")
        scale = job["MaxH_m"] / (model_top - datum)            # metres per model Z unit
        band = job["upper_height_m"] / 3.0                      # 8 m (low-rise) or 20 m (high-rise)
        xmin, ymin, xmax, ymax = frame.Min.X, frame.Min.Y, frame.Max.X, frame.Max.Y
        sx, sy = SIZE / (xmax - xmin), SIZE / (ymax - ymin)
        notes = []
        target = os.path.join(settings["output_dir"], job["case"] + ".bin")
        with open(target, "wb") as stream:
            stream.write(struct.pack("<di", band, len(shapes)))
            for ident, shape, _ in shapes:
                mesh, mesh_notes = mesher.mesh(shape)
                closed = bool(getattr(shape, "IsSolid", False) or getattr(shape, "IsClosed", False))
                vertices, faces = mesh.Vertices, mesh.Faces
                stream.write(struct.pack("<iii", vertices.Count, faces.Count, int(closed)))
                for v in vertices:
                    stream.write(struct.pack("<ddd", (v.X - xmin) * sx, (ymax - v.Y) * sy, (v.Z - datum) * scale))
                for face in faces:
                    if not face.IsTriangle:
                        raise ValueError("Mesh contains a non-triangular face.")
                    stream.write(struct.pack("<iii", face.A, face.B, face.C))
                notes.append(dict(id=ident, closed=closed, triangles=faces.Count, notes=mesh_notes))
        record = dict(case=job["case"], band_width_m=band, frame_corners=corners(frame), ground_datum_Z=datum,
                      model_top_Z=model_top, meters_per_Z_unit=scale, MaxH_m=job["MaxH_m"], objects=notes)
        with io.open(os.path.join(settings["output_dir"], job["case"] + ".json"), "w", encoding="utf-8") as stream:
            stream.write(unicode(json.dumps(record, indent=2)))
    finally:
        model.Dispose()


def main():
    config = Environment.GetEnvironmentVariable("FOAR_ENCODING_CONFIG")
    with io.open(config, "r", encoding="utf-8") as stream:
        settings = json.load(stream)
    if not os.path.isdir(settings["output_dir"]):
        os.makedirs(settings["output_dir"])
    mesher = GrasshopperMesher(settings["gh_definition"])
    errors = []
    try:
        for job in settings["cases"]:
            try:
                export_case(job, settings, mesher)
            except Exception:
                errors.append(dict(case=job["case"], error=traceback.format_exc()))
    finally:
        mesher.close()
    with io.open(os.path.join(settings["output_dir"], "errors.json"), "w", encoding="utf-8") as stream:
        stream.write(unicode(json.dumps(errors, indent=2)))
    print("Exported {0} cases, {1} errors".format(len(settings["cases"]) - len(errors), len(errors)))


if __name__ == "__main__":
    main()
