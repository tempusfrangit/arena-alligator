//! Low-level zero-copy access to arena memory.
//!
//! Available with the `hazmat-raw-access` feature. Types here expose
//! raw pointers and unsafe freeze semantics for single-ring arenas
//! (`RawFixedArena`, `RawBuddyArena`) and elastic multi-ring arenas
//! (`RawElasticFixedArena`, `RawElasticBuddyArena`).
//!
//! Freezing a raw region returns ordinary [`bytes::Bytes`]. Clones,
//! slices, and downstream `Bytes` helpers keep the arena backing
//! allocation pinned until the final reference drops.
//!
//! With the `async-alloc` feature, this module also contains the async arena
//! types `AsyncRawFixedArena`, `AsyncRawBuddyArena`,
//! `AsyncRawElasticFixedArena`, and `AsyncRawElasticBuddyArena`.

#[cfg(all(feature = "hazmat-raw-access", feature = "async-alloc"))]
mod async_raw;
#[cfg(feature = "hazmat-raw-access")]
mod raw_region;

#[cfg(feature = "hazmat-raw-access")]
pub use crate::elastic::{RawElasticBuddyArena, RawElasticFixedArena};
#[cfg(all(feature = "hazmat-raw-access", feature = "async-alloc"))]
pub use async_raw::{
    AsyncRawBuddyArena, AsyncRawElasticBuddyArena, AsyncRawElasticFixedArena, AsyncRawFixedArena,
};
#[cfg(feature = "hazmat-raw-access")]
pub use raw_region::{RawBuddyArena, RawFixedArena, RawFreezeError, RawRegion};
