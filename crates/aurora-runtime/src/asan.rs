//! Telling AddressSanitizer where a hand-rolled allocator's memory is live.
//!
//! # Why this exists
//!
//! Aurora hands out interior pointers from three bump allocators - the region
//! [`Arena`](crate::Arena), the [`VStack`](crate::vstack) and the ECS
//! [`Store`](crate::Store)'s chunked component columns. Each of them is one
//! large `Vec<u8>` (or `Box<[u8]>`) that the allocator sees as a SINGLE live
//! object, so to ASan every byte of it is legal to touch. An overrun from one
//! slot into the next, a read of arena space that `region_release` gave back,
//! or a read of a component row a despawn vacated are all inside that one
//! object, and the sanitiser is silent.
//!
//! That silence is not a proof of anything: a run of the whole runtime and
//! codegen test suite under `-Zsanitizer=address` produced 245 tests and ZERO
//! reports at the same time as the region arena was measurably destroying live
//! data (AUDIT 12). `tools/asan.sh` without this module reports "clean" for a
//! process that is corrupting itself.
//!
//! # The shape
//!
//! ASan exports a manual shadow-memory API for exactly this case. Two calls,
//! and one rule for each allocator:
//!
//! - the moment backing store is created it is POISONED: nothing in it is live;
//! - an allocation UNPOISONS exactly the bytes it hands out;
//! - a free, pop, release or reset POISONS exactly the bytes it takes back.
//!
//! Everything here compiles to nothing at all unless the `sanitizer` feature is
//! on, so the release runtime pays not one instruction. That is also why it is
//! ONE module rather than three copies: three copies is three chances for one of
//! them to poison a range it is about to write to, and that failure looks like a
//! sanitiser bug rather than ours.
//!
//! # Why a Cargo feature and not `cfg(sanitize = "address")`
//!
//! `cfg(sanitize)` is what rustc sets, and it would be the honest condition -
//! but it is unstable (`error[E0658]`), so naming it makes the crate refuse to
//! build on stable at all, for everybody, all the time. The feature is off by
//! default and `tools/asan.sh` - the only supported way to run a sanitiser here -
//! always passes it, together with `-Zsanitizer=address`. Turning it on WITHOUT
//! the sanitizer fails at LINK time on the two `__asan_*` symbols, which is a
//! loud wrong answer rather than a quiet one.
//!
//! # Using it
//!
//! An allocator must UNPOISON before it writes to a range itself. The arena
//! fills released space with `0xDE` poison bytes, and doing that to
//! ASan-poisoned memory is itself a diagnosable write - so the order is always
//! `unpoison`, write, `poison`, never the other way round.
//!
//! **Place in the graph.** Leaf: depends on nothing, not even the rest of the
//! runtime.
//!
//! **Never.** Never used to hide a report. Poisoning is a statement that the
//! bytes are dead; if a range is live, saying otherwise turns a real defect
//! into a false one somewhere else.

#[cfg(feature = "sanitizer")]
unsafe extern "C" {
    fn __asan_poison_memory_region(addr: *const std::ffi::c_void, size: usize);
    fn __asan_unpoison_memory_region(addr: *const std::ffi::c_void, size: usize);
}

/// Mark `len` bytes at `addr` as DEAD: any access to them is a sanitiser report.
///
/// A no-op unless the `sanitizer` feature is on (see the module header).
#[inline(always)]
pub(crate) fn poison(addr: *const u8, len: usize) {
    #[cfg(feature = "sanitizer")]
    if len != 0 {
        unsafe { __asan_poison_memory_region(addr.cast(), len) };
    }
    #[cfg(not(feature = "sanitizer"))]
    {
        let _ = (addr, len);
    }
}

/// Mark `len` bytes at `addr` as LIVE: accesses to them are legal again.
///
/// A no-op unless the `sanitizer` feature is on (see the module header).
#[inline(always)]
pub(crate) fn unpoison(addr: *const u8, len: usize) {
    #[cfg(feature = "sanitizer")]
    if len != 0 {
        unsafe { __asan_unpoison_memory_region(addr.cast(), len) };
    }
    #[cfg(not(feature = "sanitizer"))]
    {
        let _ = (addr, len);
    }
}

/// [`poison`] over a byte range that Rust already owns.
#[inline(always)]
pub(crate) fn poison_slice(bytes: &[u8]) {
    poison(bytes.as_ptr(), bytes.len());
}

/// [`unpoison`] over a byte range that Rust already owns.
#[inline(always)]
pub(crate) fn unpoison_slice(bytes: &[u8]) {
    unpoison(bytes.as_ptr(), bytes.len());
}

/// Whether this build can see any of it, for a test that would otherwise pass
/// by not looking.
#[inline(always)]
pub(crate) const fn enabled() -> bool {
    cfg!(feature = "sanitizer")
}
