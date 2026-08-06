//! A caller-supplied INDEX at the `extern "C"` boundary must produce a
//! diagnostic, not an abort.
//!
//! # What was wrong
//!
//! `navmesh_build` and `phys3d_add_trimesh` take a vertex buffer and a triangle
//! index buffer and never compared one against the other. An index past the end
//! reached a Rust slice index - which is a `panic!` however little it looks like
//! one - and a `panic!` cannot cross `extern "C"`:
//!
//! ```text
//! panicked at crates/aurora-runtime/src/nav3d.rs:235: index out of bounds:
//!             the len is 9 but the index is 2997
//! fatal runtime error: failed to initiate panic, error 5, aborting
//! ```
//!
//! exit 134, core dumped, and nothing in it names the program's mistake. The
//! source that produced it was ordinary Aurora - nine vertex floats and
//! `[0, 1, 999]` - with no `unsafe` anywhere.
//!
//! This is also why AUDIT item 10's survey said the boundary was clean: it
//! searched for the WORDS `panic!` and `assert!`, and every abort here goes
//! through slice indexing instead.
//!
//! # Why the tests look like this
//!
//! `fatal()` calls `exit(101)`, which would take the test binary with it, so
//! each check runs its body in a child process through `aurora-fault`. The
//! assertion is on BOTH facts that distinguish a diagnostic from a crash: exit
//! 101 with the runtime's `panic: ` prefix (not 134, not a signal), and the
//! message naming the triangle, the index and the vertex count.
//!
//! Every refusal is paired with the closest ACCEPTED mesh, so the check cannot
//! pass by refusing everything - which would be its own defect, since a level's
//! collision mesh is the thing being refused.

/// A unit tetrahedron-ish patch: 3 vertices, one triangle, all indices legal.
const VERTS: [f64; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];

fn navmesh(indices: &[i64]) {
    unsafe {
        aurora_runtime::aurora_navmesh_build(
            VERTS.as_ptr(),
            3,
            indices.as_ptr(),
            indices.len() as i64,
        );
    }
}

fn trimesh(indices: &[i64]) {
    aurora_runtime::aurora_phys3d_init(0.0, -9.81, 0.0);
    unsafe {
        aurora_runtime::aurora_phys3d_add_trimesh(
            VERTS.as_ptr(),
            3,
            indices.as_ptr(),
            indices.len() as i64,
        );
    }
}

/// The child side. One entry per case; a name with no body here is a hard
/// failure in the child, so a renamed case breaks loudly.
#[test]
fn faults() {
    aurora_fault::dispatch(&[
        ("navmesh_index_past_the_end", || navmesh(&[0, 1, 999])),
        ("navmesh_negative_index", || navmesh(&[0, -1, 2])),
        ("navmesh_index_equal_to_vcount", || navmesh(&[0, 1, 3])),
        ("navmesh_legal_mesh", || navmesh(&[0, 1, 2])),
        ("trimesh_index_past_the_end", || trimesh(&[0, 1, 999])),
        ("trimesh_negative_index", || trimesh(&[0, -1, 2])),
        ("trimesh_legal_mesh", || trimesh(&[0, 1, 2])),
    ]);
}

#[test]
fn navmesh_build_refuses_an_index_past_the_last_vertex() {
    aurora_fault::run("faults", "navmesh_index_past_the_end")
        .aborted_with("navmesh_build")
        .aborted_with("999")
        .aborted_with("3 vertices");
}

/// The one a `as usize` cast turns into 18446744073709551615.
#[test]
fn navmesh_build_refuses_a_negative_index() {
    aurora_fault::run("faults", "navmesh_negative_index")
        .aborted_with("navmesh_build")
        .aborted_with("-1");
}

/// The boundary itself: `vcount` is not a legal index, `vcount - 1` is.
#[test]
fn navmesh_build_refuses_an_index_equal_to_the_vertex_count() {
    aurora_fault::run("faults", "navmesh_index_equal_to_vcount").aborted_with("navmesh_build");
}

/// THE CONTROL. A mesh whose indices all fit must still build. Without it the
/// three checks above are satisfied by a `navmesh_build` that refuses every
/// mesh, which is a worse bug than the one being fixed.
#[test]
fn navmesh_build_still_accepts_a_legal_mesh() {
    aurora_fault::run("faults", "navmesh_legal_mesh").returned_normally();
}

#[test]
fn phys3d_add_trimesh_refuses_an_index_past_the_last_vertex() {
    aurora_fault::run("faults", "trimesh_index_past_the_end")
        .aborted_with("phys3d_add_trimesh")
        .aborted_with("999")
        .aborted_with("3 vertices");
}

#[test]
fn phys3d_add_trimesh_refuses_a_negative_index() {
    aurora_fault::run("faults", "trimesh_negative_index")
        .aborted_with("phys3d_add_trimesh")
        .aborted_with("-1");
}

/// THE CONTROL for the physics half.
#[test]
fn phys3d_add_trimesh_still_accepts_a_legal_mesh() {
    aurora_fault::run("faults", "trimesh_legal_mesh").returned_normally();
}
