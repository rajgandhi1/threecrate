//! Mesh boolean operations: union, intersection, and difference
//!
//! Implements CSG (Constructive Solid Geometry) using a BSP-tree approach.
//! The faces of each closed `TriangleMesh` define a BSP tree of its solid. The
//! faces of each mesh are then clipped by the tree of the other one, and the
//! pieces that bound the result are joined into one mesh with shared vertices.
//!
//! **Limitations**
//! - Meshes must be closed (watertight) and have outward-facing normals.
//! - Very thin or near-degenerate triangles may be dropped (area < `EPSILON²`).
//! - Shared planar faces are handled via coplanar classification but exact
//!   floating-point coincidence can produce small artefacts at seam edges.
//! - On dense meshes a few edges between sliver triangles can stay open.
//! - The tree of a convex mesh is as deep as its face count, so the running time
//!   grows with the product of the two face counts.

use nalgebra::{Point3, Vector3};
use rstar::{primitives::GeomWithData, RTree, AABB};
use std::collections::HashSet;
use threecrate_core::{Point3f, Result, TriangleMesh};

/// Numeric tolerance used for plane-side classification and degenerate checks.
const EPSILON: f64 = 1e-5;

/// Vertices closer than this become one vertex of the result.
const WELD_DISTANCE: f64 = 2.0 * EPSILON;

// ---------------------------------------------------------------------------
// Internal geometry types
// ---------------------------------------------------------------------------

/// A plane in the form `normal · x = w`.
#[derive(Debug, Clone)]
struct Plane {
    normal: Vector3<f64>,
    w: f64,
}

impl Plane {
    fn from_points(a: &Point3<f64>, b: &Point3<f64>, c: &Point3<f64>) -> Option<Self> {
        let n = (b - a).cross(&(c - a));
        let len = n.magnitude();
        if len < EPSILON * EPSILON {
            return None; // degenerate triangle
        }
        let normal = n / len;
        let w = normal.dot(&a.coords);
        Some(Plane { normal, w })
    }

    fn flip(&mut self) {
        self.normal = -self.normal;
        self.w = -self.w;
    }

    #[inline]
    fn signed_distance(&self, p: &Point3<f64>) -> f64 {
        self.normal.dot(&p.coords) - self.w
    }

    /// Find on which side of the plane `poly` lies, cutting it if it spans the plane.
    fn split(&self, poly: Polygon) -> Split {
        let mut in_front = false;
        let mut behind = false;
        for v in &poly.vertices {
            let d = self.signed_distance(v);
            in_front |= d > EPSILON;
            behind |= d < -EPSILON;
        }

        match (in_front, behind) {
            (false, false) => Split::Coplanar(poly),
            (true, false) => Split::Front(poly),
            (false, true) => Split::Back(poly),
            (true, true) => {
                let n = poly.vertices.len();
                let mut f_verts = Vec::with_capacity(n + 1);
                let mut b_verts = Vec::with_capacity(n + 1);

                for i in 0..n {
                    let vi = poly.vertices[i];
                    let vj = poly.vertices[(i + 1) % n];
                    let di = self.signed_distance(&vi);
                    let dj = self.signed_distance(&vj);

                    if di >= -EPSILON {
                        f_verts.push(vi);
                    }
                    if di <= EPSILON {
                        b_verts.push(vi);
                    }

                    // Edge crosses the plane?
                    if (di > EPSILON && dj < -EPSILON) || (di < -EPSILON && dj > EPSILON) {
                        let mid = vi + (vj - vi) * (di / (di - dj));
                        f_verts.push(mid);
                        b_verts.push(mid);
                    }
                }

                // Both parts keep the plane of the whole, which is more exact
                // than one computed from the cut vertices.
                let part = |vertices| Polygon {
                    vertices,
                    plane: poly.plane.clone(),
                };
                Split::Spanning(part(f_verts), part(b_verts))
            }
        }
    }
}

/// Where a polygon lies relative to a plane.
enum Split {
    Coplanar(Polygon),
    Front(Polygon),
    Back(Polygon),
    /// The parts in front of and behind the plane.
    Spanning(Polygon, Polygon),
}

/// A convex polygon stored as an ordered vertex list plus its precomputed plane.
#[derive(Debug, Clone)]
struct Polygon {
    vertices: Vec<Point3<f64>>,
    plane: Plane,
}

impl Polygon {
    fn triangle(a: Point3<f64>, b: Point3<f64>, c: Point3<f64>) -> Option<Self> {
        let plane = Plane::from_points(&a, &b, &c)?;
        Some(Polygon {
            vertices: vec![a, b, c],
            plane,
        })
    }

    fn flip(&mut self) {
        self.vertices.reverse();
        self.plane.flip();
    }
}

fn flip_all(polygons: &mut [Polygon]) {
    for poly in polygons {
        poly.flip();
    }
}

// ---------------------------------------------------------------------------
// BSP tree
// ---------------------------------------------------------------------------

struct BspNode {
    plane: Plane,
    /// Index of the child in [`Bsp::nodes`]. Without one, space here is outside.
    front: Option<usize>,
    /// Index of the child in [`Bsp::nodes`]. Without one, space here is inside.
    back: Option<usize>,
}

/// BSP tree of a solid. The root is the first node.
///
/// The nodes are in a flat list and no method is recursive: the tree of a convex
/// mesh has one level per face, which would overflow the stack.
struct Bsp {
    nodes: Vec<BspNode>,
}

impl Bsp {
    fn build(polygons: &[Polygon]) -> Self {
        let mut nodes: Vec<BspNode> = Vec::new();
        // Polygons still to insert, with the parent they go under and the side.
        let mut pending = vec![(polygons.to_vec(), None)];

        while let Some((polygons, parent)) = pending.pop() {
            let Some(first) = polygons.first() else {
                continue;
            };
            let plane = first.plane.clone();
            let mut front = Vec::new();
            let mut back = Vec::new();
            for poly in polygons {
                match plane.split(poly) {
                    Split::Coplanar(_) => {}
                    Split::Front(f) => front.push(f),
                    Split::Back(b) => back.push(b),
                    Split::Spanning(f, b) => {
                        front.push(f);
                        back.push(b);
                    }
                }
            }

            let index = nodes.len();
            nodes.push(BspNode {
                plane,
                front: None,
                back: None,
            });
            if let Some((parent, in_front)) = parent {
                let parent: &mut BspNode = &mut nodes[parent];
                if in_front {
                    parent.front = Some(index);
                } else {
                    parent.back = Some(index);
                }
            }
            pending.push((front, Some((index, true))));
            pending.push((back, Some((index, false))));
        }

        Bsp { nodes }
    }

    /// Swap inside and outside.
    fn invert(&mut self) {
        for node in &mut self.nodes {
            node.plane.flip();
            std::mem::swap(&mut node.front, &mut node.back);
        }
    }

    /// Remove the parts of `polygons` that are inside this solid.
    fn clip(&self, polygons: Vec<Polygon>) -> Vec<Polygon> {
        if self.nodes.is_empty() {
            return polygons;
        }

        let mut kept = Vec::with_capacity(polygons.len());
        for poly in polygons {
            let first_part = kept.len();
            let mut cut = false;
            let mut pending = vec![(0, poly.clone())];
            while let Some((index, part)) = pending.pop() {
                let node = &self.nodes[index];
                let (front, back) = match node.plane.split(part) {
                    Split::Coplanar(p) if node.plane.normal.dot(&p.plane.normal) > 0.0 => {
                        (Some(p), None)
                    }
                    Split::Coplanar(p) => (None, Some(p)),
                    Split::Front(f) => (Some(f), None),
                    Split::Back(b) => (None, Some(b)),
                    Split::Spanning(f, b) => (Some(f), Some(b)),
                };
                if let Some(front) = front {
                    match node.front {
                        Some(child) => pending.push((child, front)),
                        None => kept.push(front),
                    }
                }
                if let Some(back) = back {
                    match node.back {
                        Some(child) => pending.push((child, back)),
                        None => cut = true, // inside the solid
                    }
                }
            }
            if !cut {
                // The planes only cut the polygon into parts that all stay.
                kept.truncate(first_part);
                kept.push(poly);
            }
        }
        kept
    }
}

// ---------------------------------------------------------------------------
// Mesh ↔ polygon conversion helpers
// ---------------------------------------------------------------------------

fn mesh_to_polygons(mesh: &TriangleMesh) -> Vec<Polygon> {
    let vertex = |index: usize| mesh.vertices[index].cast::<f64>();
    mesh.faces
        .iter()
        .filter_map(|face| Polygon::triangle(vertex(face[0]), vertex(face[1]), vertex(face[2])))
        .collect()
}

type IndexedPoint = GeomWithData<[f64; 3], usize>;

/// Triangulate `polygons` into one mesh whose neighbouring faces share vertices.
fn polygons_to_mesh(polygons: Vec<Polygon>) -> TriangleMesh {
    let mut vertices: Vec<Point3<f64>> = Vec::new();
    let mut tree: RTree<IndexedPoint> = RTree::new();
    let mut faces = Vec::new();

    for poly in &polygons {
        let mut corners: Vec<usize> = Vec::with_capacity(poly.vertices.len());
        for v in &poly.vertices {
            let position = [v.x, v.y, v.z];
            let near = tree
                .nearest_neighbor_iter_with_distance_2(position)
                .next()
                .filter(|(_, distance_2)| *distance_2 <= WELD_DISTANCE * WELD_DISTANCE)
                .map(|(point, _)| point.data);
            corners.push(near.unwrap_or_else(|| {
                vertices.push(*v);
                tree.insert(IndexedPoint::new(position, vertices.len() - 1));
                vertices.len() - 1
            }));
        }
        // Fan triangulation
        for i in 1..corners.len().saturating_sub(1) {
            let face = [corners[0], corners[i], corners[i + 1]];
            if face[0] != face[1] && face[1] != face[2] && face[2] != face[0] {
                faces.push(face);
            }
        }
    }

    let faces = split_at_vertices(faces, &vertices);
    let vertices = vertices
        .iter()
        .map(|v| Point3f::new(v.x as f32, v.y as f32, v.z as f32))
        .collect();
    TriangleMesh::from_vertices_and_faces(vertices, faces)
}

/// Split the faces that have a vertex of another face in the middle of an edge.
///
/// Two faces on either side of an edge can be cut at different points of it. Only
/// edges that lack a neighbour are split, and only at vertices of such edges.
fn split_at_vertices(faces: Vec<[usize; 3]>, vertices: &[Point3<f64>]) -> Vec<[usize; 3]> {
    let edges: HashSet<(usize, usize)> = faces
        .iter()
        .flat_map(|f| [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])])
        .collect();
    let open: HashSet<(usize, usize)> = edges
        .iter()
        .copied()
        .filter(|&(a, b)| !edges.contains(&(b, a)))
        .collect();
    let ends: HashSet<usize> = open.iter().flat_map(|&(a, b)| [a, b]).collect();
    let tree = RTree::bulk_load(
        ends.into_iter()
            .map(|i| IndexedPoint::new([vertices[i].x, vertices[i].y, vertices[i].z], i))
            .collect(),
    );

    let mut out = Vec::with_capacity(faces.len());
    // Faces with a flag for the edge that starts at each corner: can it be split?
    let mut pending: Vec<([usize; 3], [bool; 3])> = faces
        .into_iter()
        .rev()
        .map(|f| {
            let is_open = |a, b| open.contains(&(a, b));
            (
                f,
                [
                    is_open(f[0], f[1]),
                    is_open(f[1], f[2]),
                    is_open(f[2], f[0]),
                ],
            )
        })
        .collect();
    while let Some((face, splittable)) = pending.pop() {
        let split = (0..3).filter(|&side| splittable[side]).find_map(|side| {
            let [a, b, c] = [face[side], face[(side + 1) % 3], face[(side + 2) % 3]];
            vertex_on_edge(a, b, c, vertices, &tree).map(|p| (side, p))
        });
        match split {
            Some((side, p)) => {
                let [a, b, c] = [face[side], face[(side + 1) % 3], face[(side + 2) % 3]];
                let (bc, ca) = (splittable[(side + 1) % 3], splittable[(side + 2) % 3]);
                pending.push(([p, b, c], [true, bc, false]));
                pending.push(([a, p, c], [true, false, ca]));
            }
            None => out.push(face),
        }
    }
    out
}

/// A vertex other than `c` that lies between `a` and `b`.
fn vertex_on_edge(
    a: usize,
    b: usize,
    c: usize,
    vertices: &[Point3<f64>],
    tree: &RTree<IndexedPoint>,
) -> Option<usize> {
    let (start, end) = (vertices[a], vertices[b]);
    let edge = end - start;
    let length_2 = edge.norm_squared();
    let margin = Vector3::repeat(WELD_DISTANCE);
    let low: [f64; 3] = (start.inf(&end) - margin).coords.into();
    let high: [f64; 3] = (start.sup(&end) + margin).coords.into();
    tree.locate_in_envelope(AABB::from_corners(low, high))
        .map(|point| point.data)
        .find(|&p| {
            let offset = vertices[p] - start;
            let along = offset.dot(&edge) / length_2;
            p != a
                && p != b
                && p != c
                && along > 0.0
                && along < 1.0
                && (offset - edge * along).norm() <= WELD_DISTANCE
        })
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Which boolean operation to perform.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BooleanOp {
    /// All regions inside A **or** B.
    Union,
    /// All regions inside both A **and** B.
    Intersection,
    /// All regions inside A but **not** B.
    Difference,
}

/// Perform a mesh boolean operation on two closed triangle meshes.
///
/// # Arguments
/// * `a` - First operand mesh (must be closed / watertight)
/// * `b` - Second operand mesh (must be closed / watertight)
/// * `op` - The boolean operation to apply
///
/// # Returns
/// A new `TriangleMesh` representing the result of the operation.
pub fn mesh_boolean(a: &TriangleMesh, b: &TriangleMesh, op: BooleanOp) -> Result<TriangleMesh> {
    match op {
        BooleanOp::Union => mesh_union(a, b),
        BooleanOp::Intersection => mesh_intersection(a, b),
        BooleanOp::Difference => mesh_difference(a, b),
    }
}

/// Compute the boolean **union** of two closed triangle meshes.
///
/// Returns a mesh containing all regions inside either `a` or `b`.
///
/// ```text
///     A.union(B)
///
///     +-------+            +-------+
///     |       |            |       |
///     |   A   |            |       |
///     |    +--+----+   =   |       +----+
///     +----+--+    |       +----+       |
///          |   B   |            |       |
///          |       |            |       |
///          +-------+            +-------+
/// ```
pub fn mesh_union(a: &TriangleMesh, b: &TriangleMesh) -> Result<TriangleMesh> {
    if a.is_empty() {
        return Ok(b.clone());
    }
    if b.is_empty() {
        return Ok(a.clone());
    }

    let mut a_polygons = mesh_to_polygons(a);
    let mut b_polygons = mesh_to_polygons(b);
    let a_bsp = Bsp::build(&a_polygons);
    let b_bsp = Bsp::build(&b_polygons);

    a_polygons = b_bsp.clip(a_polygons);
    b_polygons = a_bsp.clip(b_polygons);
    // Clipping the flipped faces removes those that coincide with a face of `a`.
    flip_all(&mut b_polygons);
    b_polygons = a_bsp.clip(b_polygons);
    flip_all(&mut b_polygons);

    a_polygons.append(&mut b_polygons);
    Ok(polygons_to_mesh(a_polygons))
}

/// Compute the boolean **intersection** of two closed triangle meshes.
///
/// Returns a mesh containing only the regions inside both `a` and `b`.
///
/// ```text
///     A.intersection(B)
///
///     +-------+
///     |       |
///     |   A   |
///     |    +--+----+   =   +--+
///     +----+--+    |       +--+
///          |   B   |
///          |       |
///          +-------+
/// ```
pub fn mesh_intersection(a: &TriangleMesh, b: &TriangleMesh) -> Result<TriangleMesh> {
    if a.is_empty() || b.is_empty() {
        return Ok(TriangleMesh::new());
    }

    let mut a_polygons = mesh_to_polygons(a);
    let mut b_polygons = mesh_to_polygons(b);
    let mut a_bsp = Bsp::build(&a_polygons);
    let mut b_bsp = Bsp::build(&b_polygons);

    a_bsp.invert();
    b_bsp.invert();
    b_polygons = a_bsp.clip(b_polygons);
    flip_all(&mut a_polygons);
    flip_all(&mut b_polygons);
    a_polygons = b_bsp.clip(a_polygons);
    b_polygons = a_bsp.clip(b_polygons);

    a_polygons.append(&mut b_polygons);
    flip_all(&mut a_polygons);
    Ok(polygons_to_mesh(a_polygons))
}

/// Compute the boolean **difference** of two closed triangle meshes (A minus B).
///
/// Returns a mesh containing only the regions inside `a` but not `b`.
///
/// ```text
///     A.difference(B)
///
///     +-------+            +-------+
///     |       |            |       |
///     |   A   |            |   A   |
///     |    +--+----+   =   |    +--+
///     +----+--+    |       +----+
///          |   B   |
///          |       |
///          +-------+
/// ```
pub fn mesh_difference(a: &TriangleMesh, b: &TriangleMesh) -> Result<TriangleMesh> {
    if a.is_empty() {
        return Ok(TriangleMesh::new());
    }
    if b.is_empty() {
        return Ok(a.clone());
    }

    let mut a_polygons = mesh_to_polygons(a);
    let mut b_polygons = mesh_to_polygons(b);
    let mut a_bsp = Bsp::build(&a_polygons);
    let b_bsp = Bsp::build(&b_polygons);

    a_bsp.invert();
    flip_all(&mut a_polygons);
    a_polygons = b_bsp.clip(a_polygons);
    b_polygons = a_bsp.clip(b_polygons);
    // Clipping the flipped faces removes those that coincide with a face of `a`.
    flip_all(&mut b_polygons);
    b_polygons = a_bsp.clip(b_polygons);
    flip_all(&mut b_polygons);

    a_polygons.append(&mut b_polygons);
    flip_all(&mut a_polygons);
    Ok(polygons_to_mesh(a_polygons))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a closed box mesh with outward-facing normals.
    /// Vertices are the 8 corners of [min, max]^3.
    fn make_box(min: Point3f, max: Point3f) -> TriangleMesh {
        let (x0, y0, z0) = (min.x, min.y, min.z);
        let (x1, y1, z1) = (max.x, max.y, max.z);
        let verts = vec![
            Point3f::new(x0, y0, z0), // 0
            Point3f::new(x1, y0, z0), // 1
            Point3f::new(x1, y1, z0), // 2
            Point3f::new(x0, y1, z0), // 3
            Point3f::new(x0, y0, z1), // 4
            Point3f::new(x1, y0, z1), // 5
            Point3f::new(x1, y1, z1), // 6
            Point3f::new(x0, y1, z1), // 7
        ];
        // Each face is CCW when viewed from outside → outward normal
        let faces = vec![
            // Bottom (z-): normal (0,0,-1)
            [0, 2, 1],
            [0, 3, 2],
            // Top (z+): normal (0,0,+1)
            [4, 5, 6],
            [4, 6, 7],
            // Front (y-): normal (0,-1,0)
            [0, 1, 5],
            [0, 5, 4],
            // Back (y+): normal (0,+1,0)
            [3, 7, 6],
            [3, 6, 2],
            // Left (x-): normal (-1,0,0)
            [0, 4, 7],
            [0, 7, 3],
            // Right (x+): normal (+1,0,0)
            [1, 2, 6],
            [1, 6, 5],
        ];
        TriangleMesh::from_vertices_and_faces(verts, faces)
    }

    // ---- empty-mesh edge cases ----

    #[test]
    fn test_union_empty_a() {
        let empty = TriangleMesh::new();
        let b = make_box(Point3f::new(0.0, 0.0, 0.0), Point3f::new(1.0, 1.0, 1.0));
        let result = mesh_union(&empty, &b).unwrap();
        assert!(!result.is_empty());
    }

    #[test]
    fn test_union_empty_b() {
        let a = make_box(Point3f::new(0.0, 0.0, 0.0), Point3f::new(1.0, 1.0, 1.0));
        let empty = TriangleMesh::new();
        let result = mesh_union(&a, &empty).unwrap();
        assert!(!result.is_empty());
    }

    #[test]
    fn test_intersection_empty() {
        let empty = TriangleMesh::new();
        let b = make_box(Point3f::new(0.0, 0.0, 0.0), Point3f::new(1.0, 1.0, 1.0));
        let result = mesh_intersection(&empty, &b).unwrap();
        assert!(result.is_empty());
    }

    #[test]
    fn test_difference_empty_a() {
        let empty = TriangleMesh::new();
        let b = make_box(Point3f::new(0.0, 0.0, 0.0), Point3f::new(1.0, 1.0, 1.0));
        let result = mesh_difference(&empty, &b).unwrap();
        assert!(result.is_empty());
    }

    #[test]
    fn test_difference_empty_b() {
        let a = make_box(Point3f::new(0.0, 0.0, 0.0), Point3f::new(1.0, 1.0, 1.0));
        let empty = TriangleMesh::new();
        let result = mesh_difference(&a, &empty).unwrap();
        assert!(!result.is_empty());
    }

    // ---- non-overlapping meshes ----

    #[test]
    fn test_union_non_overlapping() {
        // Two unit cubes separated along X
        let a = make_box(Point3f::new(0.0, 0.0, 0.0), Point3f::new(1.0, 1.0, 1.0));
        let b = make_box(Point3f::new(5.0, 0.0, 0.0), Point3f::new(6.0, 1.0, 1.0));
        let result = mesh_union(&a, &b).unwrap();
        // Both boxes should be fully preserved
        assert!(!result.is_empty());
        assert!(
            result.face_count() >= 24,
            "expected ≥24 faces, got {}",
            result.face_count()
        );
    }

    #[test]
    fn test_intersection_non_overlapping() {
        let a = make_box(Point3f::new(0.0, 0.0, 0.0), Point3f::new(1.0, 1.0, 1.0));
        let b = make_box(Point3f::new(5.0, 0.0, 0.0), Point3f::new(6.0, 1.0, 1.0));
        let result = mesh_intersection(&a, &b).unwrap();
        // No overlap → empty result
        assert!(
            result.is_empty(),
            "non-overlapping intersection should be empty, got {} faces",
            result.face_count()
        );
    }

    #[test]
    fn test_difference_non_overlapping() {
        let a = make_box(Point3f::new(0.0, 0.0, 0.0), Point3f::new(1.0, 1.0, 1.0));
        let b = make_box(Point3f::new(5.0, 0.0, 0.0), Point3f::new(6.0, 1.0, 1.0));
        let result = mesh_difference(&a, &b).unwrap();
        // B doesn't touch A → result should be A unchanged
        assert!(!result.is_empty());
        assert!(
            result.face_count() >= 12,
            "expected ≥12 faces, got {}",
            result.face_count()
        );
    }

    // ---- overlapping meshes ----

    #[test]
    fn test_union_overlapping() {
        // Two unit cubes that partially overlap
        let a = make_box(Point3f::new(0.0, 0.0, 0.0), Point3f::new(2.0, 2.0, 2.0));
        let b = make_box(Point3f::new(1.0, 1.0, 1.0), Point3f::new(3.0, 3.0, 3.0));
        let result = mesh_union(&a, &b).unwrap();
        assert!(
            !result.is_empty(),
            "union of overlapping boxes must not be empty"
        );
    }

    #[test]
    fn test_intersection_overlapping() {
        let a = make_box(Point3f::new(0.0, 0.0, 0.0), Point3f::new(2.0, 2.0, 2.0));
        let b = make_box(Point3f::new(1.0, 1.0, 1.0), Point3f::new(3.0, 3.0, 3.0));
        let result = mesh_intersection(&a, &b).unwrap();
        assert!(
            !result.is_empty(),
            "intersection of overlapping boxes must not be empty"
        );
        // The intersection is the unit cube [1,2]^3 → should have at most as many faces as either input
        assert!(result.face_count() <= a.face_count() + b.face_count() + 50);
    }

    #[test]
    fn test_difference_overlapping() {
        let a = make_box(Point3f::new(0.0, 0.0, 0.0), Point3f::new(2.0, 2.0, 2.0));
        let b = make_box(Point3f::new(1.0, 1.0, 1.0), Point3f::new(3.0, 3.0, 3.0));
        let result = mesh_difference(&a, &b).unwrap();
        assert!(
            !result.is_empty(),
            "A minus partially-overlapping B must not be empty"
        );
    }

    #[test]
    fn test_difference_a_fully_contains_b() {
        // B is entirely inside A → difference cuts a hole
        let a = make_box(Point3f::new(0.0, 0.0, 0.0), Point3f::new(4.0, 4.0, 4.0));
        let b = make_box(Point3f::new(1.0, 1.0, 1.0), Point3f::new(2.0, 2.0, 2.0));
        let result = mesh_difference(&a, &b).unwrap();
        assert!(
            !result.is_empty(),
            "difference with interior hole must not be empty"
        );
    }

    #[test]
    fn test_intersection_a_fully_contains_b() {
        // B fully inside A → intersection == B
        let a = make_box(Point3f::new(0.0, 0.0, 0.0), Point3f::new(4.0, 4.0, 4.0));
        let b = make_box(Point3f::new(1.0, 1.0, 1.0), Point3f::new(2.0, 2.0, 2.0));
        let result = mesh_intersection(&a, &b).unwrap();
        assert!(
            !result.is_empty(),
            "intersection when B inside A must not be empty"
        );
    }

    // ---- BooleanOp dispatch ----

    #[test]
    fn test_mesh_boolean_dispatch() {
        let a = make_box(Point3f::new(0.0, 0.0, 0.0), Point3f::new(2.0, 2.0, 2.0));
        let b = make_box(Point3f::new(1.0, 1.0, 1.0), Point3f::new(3.0, 3.0, 3.0));

        let u = mesh_boolean(&a, &b, BooleanOp::Union).unwrap();
        let i = mesh_boolean(&a, &b, BooleanOp::Intersection).unwrap();
        let d = mesh_boolean(&a, &b, BooleanOp::Difference).unwrap();

        assert!(!u.is_empty());
        assert!(!i.is_empty());
        assert!(!d.is_empty());
    }

    // ---- larger curved meshes ----

    /// A closed sphere with `2 * segments * (rings - 1)` faces.
    fn make_sphere(center: Point3f, rings: usize, segments: usize) -> TriangleMesh {
        use std::f32::consts::PI;
        let mut vertices = vec![Point3f::new(center.x, center.y, center.z + 1.0)];
        for ring in 1..rings {
            let theta = PI * ring as f32 / rings as f32;
            for segment in 0..segments {
                let phi = 2.0 * PI * segment as f32 / segments as f32;
                vertices.push(Point3f::new(
                    center.x + theta.sin() * phi.cos(),
                    center.y + theta.sin() * phi.sin(),
                    center.z + theta.cos(),
                ));
            }
        }
        vertices.push(Point3f::new(center.x, center.y, center.z - 1.0));

        let south = vertices.len() - 1;
        let at = |ring: usize, segment: usize| 1 + (ring - 1) * segments + segment % segments;
        let mut faces = Vec::new();
        for s in 0..segments {
            faces.push([0, at(1, s), at(1, s + 1)]);
            for ring in 1..rings - 1 {
                faces.push([at(ring, s), at(ring + 1, s), at(ring + 1, s + 1)]);
                faces.push([at(ring, s), at(ring + 1, s + 1), at(ring, s + 1)]);
            }
            faces.push([south, at(rings - 1, s + 1), at(rings - 1, s)]);
        }
        TriangleMesh::from_vertices_and_faces(vertices, faces)
    }

    fn volume(mesh: &TriangleMesh) -> f64 {
        let vertex = |i: usize| mesh.vertices[i].cast::<f64>().coords;
        mesh.faces
            .iter()
            .map(|f| vertex(f[0]).dot(&vertex(f[1]).cross(&vertex(f[2]))) / 6.0)
            .sum()
    }

    fn two_spheres(rings: usize, segments: usize) -> [TriangleMesh; 2] {
        [
            make_sphere(Point3f::new(0.0, 0.0, 0.0), rings, segments),
            make_sphere(Point3f::new(0.53, 0.31, 0.17), rings, segments),
        ]
    }

    #[test]
    fn test_large_meshes_do_not_overflow_the_stack() {
        let [a, b] = two_spheres(30, 40);
        assert_eq!(a.faces.len(), 2320);
        let volume_a = volume(&a);
        // A small stack makes this independent of the platform's default.
        let union = std::thread::Builder::new()
            .stack_size(256 * 1024)
            .spawn(move || mesh_union(&a, &b).unwrap())
            .unwrap()
            .join()
            .unwrap();
        assert!(volume(&union) > volume_a);
    }

    #[test]
    fn test_sphere_results_are_closed_and_have_the_right_volume() {
        let [a, b] = two_spheres(20, 40);
        let union = mesh_union(&a, &b).unwrap();
        let intersection = mesh_intersection(&a, &b).unwrap();
        let difference = mesh_difference(&a, &b).unwrap();

        for (name, mesh) in [
            ("union", &union),
            ("intersection", &intersection),
            ("difference", &difference),
        ] {
            let report = threecrate_core::analyze_mesh(mesh);
            assert_eq!(report.boundary_edges, 0, "{name}");
            assert_eq!(report.inconsistent_edges, 0, "{name}");
            assert!(mesh.faces.len() < 4 * a.faces.len(), "{name}");
        }

        let (volume_a, volume_b) = (volume(&a), volume(&b));
        let common = volume(&intersection);
        assert!(common > 0.0 && common < volume_a);
        assert!((volume(&union) - (volume_a + volume_b - common)).abs() < 1e-4);
        assert!((volume(&difference) - (volume_a - common)).abs() < 1e-4);
    }

    #[test]
    fn test_box_results_are_closed_and_have_the_right_volume() {
        let a = make_box(Point3f::new(0.0, 0.0, 0.0), Point3f::new(2.0, 2.0, 2.0));
        // One box overlaps a corner; the other also shares two face planes.
        for (b, common) in [
            (
                make_box(Point3f::new(1.0, 1.0, 1.0), Point3f::new(3.0, 3.0, 3.0)),
                1.0,
            ),
            (
                make_box(Point3f::new(1.0, 0.0, 0.0), Point3f::new(3.0, 1.0, 3.0)),
                2.0,
            ),
        ] {
            let union = mesh_union(&a, &b).unwrap();
            let intersection = mesh_intersection(&a, &b).unwrap();
            let difference = mesh_difference(&a, &b).unwrap();
            for (mesh, expected) in [
                (&union, 8.0 + volume(&b) - common),
                (&intersection, common),
                (&difference, 8.0 - common),
            ] {
                let report = threecrate_core::analyze_mesh(mesh);
                assert_eq!(report.boundary_edges, 0, "{report:?}");
                assert!((volume(mesh) - expected).abs() < 1e-4, "{}", volume(mesh));
            }
        }
    }
}
