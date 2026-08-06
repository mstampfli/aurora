//! Bounds checking at the `extern "C"` boundary.
//!
//! # Why this exists
//!
//! A host function's `# Safety` section can promise that a POINTER is valid and
//! still be wrong about the program, because the scalars travelling beside the
//! pointer - indices, counts, sizes - come from Aurora source and nothing has
//! looked at them. `navmesh_build(verts, indices)` with a triangle index of 999
//! against nine vertices is ordinary Aurora with no `unsafe` anywhere in it, and
//! what it produced was:
//!
//! ```text
//! panicked at crates/aurora-runtime/src/nav3d.rs:235: index out of bounds
//! fatal runtime error: failed to initiate panic, error 5, aborting
//! ```
//!
//! exit 134, core dumped, and not one word naming the program's mistake. A
//! `panic!` cannot cross `extern "C"` (AUDIT 10), and a Rust slice index is a
//! `panic!` however little it looks like one - which is exactly why item 10's
//! survey, which searched for the WORDS `panic!` and `assert!`, reported the
//! boundary clean.
//!
//! # The shape
//!
//! Two layers, so the check is testable without killing the process:
//!
//! - a PURE function that finds the first offending index and says which one it
//!   was ([`bad_triangle_index`]), unit-tested directly;
//! - a thin wrapper that turns that into [`crate::fatal`] - the one way to die
//!   in this runtime - naming the builtin, the triangle, the corner, the index
//!   and the vertex count.
//!
//! **Place in the graph.** Leaf inside `aurora-runtime`; depends only on
//! `crate::fatal`.
//!
//! **Never.** Never returns a clamped or defaulted index. A silently clamped
//! triangle builds a mesh the program did not describe, and the character that
//! then walks through a wall is a bug report about the wrong subsystem.

use crate::fatal;

/// Where an index went out of range: `(triangle, corner, index)`.
///
/// `corner` is 0, 1 or 2 - which vertex OF the triangle was wrong - because
/// "triangle 12 is bad" sends the reader to the wrong three numbers.
pub(crate) type BadIndex = (usize, usize, i64);

/// The first triangle index in `indices` that does not name one of `vcount`
/// vertices, or `None` if every one of them does.
///
/// `indices` is read as consecutive triples; a trailing partial triangle is not
/// an index error and is left to the caller's `chunks_exact(3)` to drop.
/// Negative indices are out of range, which is the case a `usize` cast would
/// turn into an enormous positive one.
pub(crate) fn bad_triangle_index(indices: &[i64], vcount: i64) -> Option<BadIndex> {
    for (t, c) in indices.chunks_exact(3).enumerate() {
        for (corner, &i) in c.iter().enumerate() {
            if i < 0 || i >= vcount {
                return Some((t, corner, i));
            }
        }
    }
    None
}

/// Refuse a triangle index buffer that does not fit `vcount` vertices, naming
/// what was wrong, instead of letting a slice index abort the process.
///
/// `builtin` is the Aurora-visible name, so the message points at the call the
/// programmer wrote rather than at a line of Rust.
pub(crate) fn check_triangle_indices(builtin: &str, indices: &[i64], vcount: i64) {
    if let Some((t, corner, i)) = bad_triangle_index(indices, vcount) {
        fatal(format_args!(
            "{builtin}: triangle {t} corner {corner} names vertex {i}, \
             but the mesh has {vcount} vertices (valid indices are 0..{})",
            vcount - 1
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mesh_whose_indices_all_fit_is_accepted() {
        assert_eq!(bad_triangle_index(&[0, 1, 2, 2, 1, 0], 3), None);
        // The last legal index is vcount - 1, and it must be legal: an
        // off-by-one here would refuse every correct mesh instead.
        assert_eq!(bad_triangle_index(&[0, 1, 2], 3), None);
    }

    #[test]
    fn an_index_at_or_past_the_vertex_count_is_found() {
        assert_eq!(bad_triangle_index(&[0, 1, 3], 3), Some((0, 2, 3)));
        assert_eq!(bad_triangle_index(&[0, 1, 999], 3), Some((0, 2, 999)));
        // ...and it is found in whichever triangle it is in, not just the first.
        assert_eq!(bad_triangle_index(&[0, 1, 2, 0, 7, 2], 3), Some((1, 1, 7)));
    }

    #[test]
    fn a_negative_index_is_out_of_range() {
        // The case a `as usize` cast turns into 18446744073709551615 and a
        // slice index turns into an abort.
        assert_eq!(bad_triangle_index(&[0, -1, 2], 3), Some((0, 1, -1)));
    }

    #[test]
    fn a_trailing_partial_triangle_is_not_an_index_error() {
        // `chunks_exact(3)` drops it; the check must agree rather than read
        // past the buffer looking for a third corner.
        assert_eq!(bad_triangle_index(&[0, 1, 2, 0, 1], 3), None);
    }

    #[test]
    fn an_empty_mesh_has_no_bad_index() {
        assert_eq!(bad_triangle_index(&[], 3), None);
        // vcount 0 with any index at all is bad, including 0.
        assert_eq!(bad_triangle_index(&[0, 0, 0], 0), Some((0, 0, 0)));
    }
}
