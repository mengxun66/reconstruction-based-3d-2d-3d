using System;
using System.Collections.Generic;
using System.IO;

internal static class ProjectBands
{
    private const int Size = 512;
    private const double ZTolerance = 0.00001;

    private struct Vertex
    {
        public double X, Y, Z;
        public Vertex(BinaryReader source)
        {
            X = source.ReadDouble();
            Y = source.ReadDouble();
            Z = source.ReadDouble();
        }
    }

    private struct Hit
    {
        public double Z;
        public int Signs;
        public Hit(double z, int signs) { Z = z; Signs = signs; }
    }

    private static void AddTriangle(List<Hit>[] pixels, Vertex a, Vertex b, Vertex c)
    {
        double bx = b.X - a.X, by = b.Y - a.Y;
        double cx = c.X - a.X, cy = c.Y - a.Y;
        double cross = bx * cy - by * cx;
        if (Math.Abs(cross) < 1e-12) return;
        int sign = cross < 0 ? 1 : 2; // Y points down on PNG, so negative is a +Z normal.
        int x0 = Math.Max(0, (int)Math.Ceiling(Math.Min(a.X, Math.Min(b.X, c.X)) - .5));
        int x1 = Math.Min(Size - 1, (int)Math.Floor(Math.Max(a.X, Math.Max(b.X, c.X)) - .5));
        int y0 = Math.Max(0, (int)Math.Ceiling(Math.Min(a.Y, Math.Min(b.Y, c.Y)) - .5));
        int y1 = Math.Min(Size - 1, (int)Math.Floor(Math.Max(a.Y, Math.Max(b.Y, c.Y)) - .5));
        for (int y = y0; y <= y1; y++)
            for (int x = x0; x <= x1; x++)
            {
                double dx = x + .5 - a.X, dy = y + .5 - a.Y;
                double u = (dx * cy - dy * cx) / cross;
                double v = (bx * dy - by * dx) / cross;
                if (u < -1e-9 || v < -1e-9 || u + v > 1 + 1e-9) continue;
                int i = y * Size + x;
                if (pixels[i] == null) pixels[i] = new List<Hit>(4);
                pixels[i].Add(new Hit(a.Z + u * (b.Z - a.Z) + v * (c.Z - a.Z), sign));
            }
    }

    private static int TopFirst(Hit left, Hit right) { return right.Z.CompareTo(left.Z); }

    private static int CollapseHits(List<Hit> hits)
    {
        hits.Sort(TopFirst);
        int count = 1;
        for (int i = 1; i < hits.Count; i++)
        {
            Hit prior = hits[count - 1];
            if (prior.Z - hits[i].Z <= ZTolerance)
            {
                prior.Signs |= hits[i].Signs;
                hits[count - 1] = prior;
            }
            else hits[count++] = hits[i];
        }
        return count;
    }

    private static void Surface(float[] output, int pixel, double z, double band)
    {
        if (z <= 0) return;
        int layer = Math.Min(2, Math.Max(0, (int)Math.Ceiling(z / band) - 1));
        Save(output, pixel, layer, z, band);
    }

    private static void Save(float[] output, int pixel, int layer, double z, double band)
    {
        int i = pixel * 3 + layer;
        float local = (float)Math.Min(band, z - layer * band);
        if (local > output[i]) output[i] = local;
    }

    private static void Interval(float[] output, int pixel, double upper, double lower, double band)
    {
        for (int layer = 0; layer < 3; layer++)
        {
            double clippedUpper = Math.Min(upper, (layer + 1) * band);
            if (clippedUpper > Math.Max(lower, layer * band) + ZTolerance)
                Save(output, pixel, layer, clippedUpper, band);
        }
    }

    private static void ProjectObject(BinaryReader source, float[] output, bool[] unresolved, double band, int shape)
    {
        int vertexCount = source.ReadInt32();
        int faceCount = source.ReadInt32();
        bool closed = source.ReadInt32() != 0;
        var vertices = new Vertex[vertexCount];
        for (int i = 0; i < vertexCount; i++) vertices[i] = new Vertex(source);
        var pixels = new List<Hit>[Size * Size];
        for (int i = 0; i < faceCount; i++)
            AddTriangle(pixels, vertices[source.ReadInt32()], vertices[source.ReadInt32()], vertices[source.ReadInt32()]);

        int topUp = 0, topDown = 0;
        var counts = new int[pixels.Length];
        for (int i = 0; i < pixels.Length; i++)
        {
            var hits = pixels[i];
            if (hits == null) continue;
            counts[i] = CollapseHits(hits);
            if (hits[0].Signs == 1) topUp++;
            if (hits[0].Signs == 2) topDown++;
        }
        int topSign = topUp >= topDown ? 1 : 2;
        int affected = 0, uncertain = 0;
        var unresolvedCuts = new int[2];
        for (int i = 0; i < pixels.Length; i++)
        {
            var hits = pixels[i];
            int count = counts[i];
            if (count == 0) continue;
            affected++;
            // Real cap intersections are inferred from paired surface crossings.
            // Merged opposite-facing hits at a tangent are surfaces, not crossings.
            double upper = Double.NaN;
            for (int j = 0; j < count; j++)
            {
                Hit hit = hits[j];
                if (hit.Signs == 3)
                {
                    Surface(output, i, hit.Z, band);
                    continue;
                }
                if (closed)
                {
                    if (Double.IsNaN(upper))
                    {
                        upper = hit.Z;
                        Surface(output, i, upper, band);
                    }
                    else
                    {
                        Interval(output, i, upper, hit.Z, band);
                        upper = Double.NaN;
                    }
                }
                else if (hit.Signs == topSign)
                {
                    upper = hit.Z;
                    Surface(output, i, upper, band);
                }
                else if (!Double.IsNaN(upper))
                {
                    Interval(output, i, upper, hit.Z, band);
                    upper = Double.NaN;
                }
            }
            if (!closed) Surface(output, i, hits[0].Z, band);
            if (!Double.IsNaN(upper)) uncertain++;
            if (!closed || !Double.IsNaN(upper))
                for (int j = 0; j < 2; j++)
                {
                    double cut = (j + 1) * band;
                    if (hits[0].Z > cut + ZTolerance && hits[count - 1].Z > cut + ZTolerance &&
                        !Double.IsNaN(upper))
                    {
                        unresolvedCuts[j]++;
                        unresolved[i * 2 + j] = true;
                    }
                }
        }
        Console.WriteLine("{0},{1},{2},{3},{4}", shape, affected, uncertain, unresolvedCuts[0], unresolvedCuts[1]);
    }

    private static void Main(string[] args)
    {
        using (var source = new BinaryReader(File.OpenRead(args[0])))
        {
            double band = source.ReadDouble();
            if (band != 8 && band != 20) throw new InvalidDataException("Unexpected band width");
            int shapeCount = source.ReadInt32();
            var output = new float[Size * Size * 3];
            var unresolved = new bool[Size * Size * 2];
            for (int shape = 0; shape < shapeCount; shape++) ProjectObject(source, output, unresolved, band, shape);
            int[] uncovered = new int[2];
            for (int i = 0; i < Size * Size; i++)
                for (int layer = 0; layer < 2; layer++)
                    if (unresolved[i * 2 + layer] && output[i * 3 + layer] < band - ZTolerance)
                        uncovered[layer]++;
            Console.WriteLine("uncovered,{0},{1}", uncovered[0], uncovered[1]);
            if (source.BaseStream.Position != source.BaseStream.Length) throw new InvalidDataException("Unexpected trailing mesh data");
            using (var target = new BinaryWriter(File.Create(args[1])))
                foreach (float value in output) target.Write(value);
        }
    }
}
