use alloc::boxed::Box;
use alloc::sync::Arc;
use core::fmt;
use core::future::Future;
use core::ops::Deref;
use core::pin::Pin;
use core::task::{Context, Poll};
use std::sync::atomic::Ordering as AtomicOrdering;
use std::time::Instant;

use tokio::sync::Notify;
use tokio::sync::futures::OwnedNotified;
use tokio::sync::oneshot;

use crate::buffer::Buffer;
use crate::sync::Mutex;
use crate::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering, fence};
use crate::sync::cell::UnsafeCell;
use crate::{BuddyArena, FixedArena};

// ---------------------------------------------------------------------------
// Waiter traits
// ---------------------------------------------------------------------------

/// Wait strategy for fixed arena async allocation.
///
/// Fixed arenas have uniform slot sizes, so no order awareness is needed.
pub trait Waiter: Send + Sync + 'static {
    /// Future returned when a waiter registers interest in allocation progress.
    type Registration: WaitRegistration;

    /// Register a waiter before retrying allocation.
    fn register(&self) -> Self::Registration;

    /// Wake one waiter after a slot becomes available.
    ///
    /// This method must see each registration that
    /// [`prepare()`](WaitRegistration::prepare) armed before the slot became
    /// available. To decide that there is no waiter, read the state that
    /// `prepare()` writes with
    /// [`Ordering::SeqCst`](core::sync::atomic::Ordering::SeqCst), or read it
    /// while you hold a lock that `prepare()` holds for its write. A read with
    /// a weaker ordering can miss a registration. Then the waiter stays parked
    /// while a slot is free.
    fn wake(&self);
}

/// Wait strategy for buddy arena async allocation.
///
/// Buddy arenas have per-order block sizes. A waiter registers at the order
/// of its request. A free block can serve a request of its order or of a
/// lower order. Thus one call to [`wake`](BuddyWaiter::wake) gives a wake to
/// each of these orders that has a waiter.
///
/// The allocation loop makes one attempt before it registers. A request
/// that finds a free block does not call [`register`](BuddyWaiter::register).
pub trait BuddyWaiter: Send + Sync + 'static {
    /// Future returned when a waiter registers interest.
    type Registration: WaitRegistration;

    /// Register a waiter at the given allocation order.
    fn register(&self, order: usize) -> Self::Registration;

    /// Wake waiters after a block of order `freed_order` becomes available.
    ///
    /// This method must wake at least one waiter of each order from 0 to
    /// `freed_order` that has a waiter. One wake for each call is not
    /// sufficient. The waiter that gets the wake can take a different free
    /// block. Then this block stays free, and a waiter of a different order
    /// that can use it stays parked.
    ///
    /// The arena calls this method after a free. While an async allocation
    /// call waits for a block, the arena also calls this method after an
    /// allocation that splits a block, one time for each block that the split
    /// makes available. Such a call can come from the allocation attempt of a
    /// task that has an armed registration.
    ///
    /// This method must see each registration that
    /// [`prepare()`](WaitRegistration::prepare) armed before the block became
    /// available. To decide that an order has no waiter, read the state that
    /// `prepare()` writes with
    /// [`Ordering::SeqCst`](core::sync::atomic::Ordering::SeqCst), or read it
    /// while you hold a lock that `prepare()` holds for its write. A read with
    /// a weaker ordering can miss a registration. Then the waiter stays parked
    /// while a block is free.
    fn wake(&self, freed_order: usize);
}

/// Registration returned by waiter traits.
pub trait WaitRegistration: Future<Output = ()> {
    /// Arm the registration before the post-registration allocation retry.
    ///
    /// The registration must be visible to `wake()` when this method returns.
    /// The allocation loop calls this method, then makes an allocation
    /// attempt, then awaits the registration. A free makes the memory
    /// available, then calls `wake()`. If this method returns before the
    /// registration is visible, the attempt and the wake can miss each other.
    /// Then the waiter stays parked while memory is free.
    ///
    /// `wake()` can also read state that a different registration wrote, for
    /// example the head of a queue. Then this method must synchronize with
    /// that write, for example with a lock, before it returns.
    fn prepare(self: Pin<&mut Self>);

    /// Revoke the registration when the post-registration retry succeeds
    /// before the allocation loop awaits the registration. The loop does not
    /// call this method after the registration completes.
    fn revoke(self: Pin<&mut Self>);

    /// Consume a completed wake after the fixed allocation loop retries.
    ///
    /// The loop calls this method after that allocation attempt, whether the
    /// attempt succeeds or fails. A failed retry shows that the slot is not
    /// available, so the drop must not forward the handled wake. A drop without
    /// a call to this method must keep the cancellation propagation that the
    /// implementation gives, if it has one.
    ///
    /// The default is a no-op for registrations that do not use an
    /// acknowledgement. An implementation that forwards completed wakes on drop
    /// must override this method. A wrapper around such a registration must call
    /// this method on the registration that it wraps.
    fn consume(self: Pin<&mut Self>) {}
}

// ---------------------------------------------------------------------------
// Wake handles (type-erased dispatch for arena inner structs)
// ---------------------------------------------------------------------------

pub(crate) trait WakeOne: Send + Sync {
    fn wake(&self);
}

impl<W: Waiter> WakeOne for W {
    fn wake(&self) {
        Waiter::wake(self);
    }
}

/// Invoke a wake callback during cleanup, containing any secondary panic when
/// the current thread is already unwinding so a panicking custom waiter cannot
/// abort the process.
#[inline]
pub(crate) fn wake_containing_secondary_panic(f: impl FnOnce()) {
    if std::thread::panicking() {
        if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
            // Drop the secondary panic payload inside a second `catch_unwind`
            // and forget any tertiary payload so a panicking payload destructor
            // cannot trigger a double-panic abort during active unwinding.
            if let Err(nested) =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || drop(payload)))
            {
                core::mem::forget(nested);
            }
        }
    } else {
        f();
    }
}

#[derive(Clone)]
pub(crate) struct WakeHandle {
    inner: Arc<dyn WakeOne>,
}

impl WakeHandle {
    pub(crate) fn new<W: Waiter>(waiters: Arc<W>) -> Self {
        let inner: Arc<dyn WakeOne> = waiters;
        Self { inner }
    }

    pub(crate) fn wake(&self) {
        self.inner.wake();
    }
}

pub(crate) trait BuddyWakeOne: Send + Sync {
    fn wake(&self, freed_order: usize);
}

impl<W: BuddyWaiter> BuddyWakeOne for W {
    fn wake(&self, freed_order: usize) {
        BuddyWaiter::wake(self, freed_order);
    }
}

#[derive(Clone)]
pub(crate) struct BuddyWakeHandle {
    inner: Arc<dyn BuddyWakeOne>,
}

impl BuddyWakeHandle {
    pub(crate) fn new<W: BuddyWaiter>(waiters: Arc<W>) -> Self {
        let inner: Arc<dyn BuddyWakeOne> = waiters;
        Self { inner }
    }

    pub(crate) fn wake(&self, freed_order: usize) {
        self.inner.wake(freed_order);
    }
}

// ---------------------------------------------------------------------------
// WaiterEntry — CAS-arbitrated shared state between queue and registration
// ---------------------------------------------------------------------------

const LIVE: u8 = 0;
const WOKEN: u8 = 1;
const REVOKED: u8 = 2;

#[derive(Clone, Copy)]
#[repr(u8)]
enum Claim {
    Wake = WOKEN,
    Revoke = REVOKED,
}

// The sender type is generic only so that the loom model can use a payload that
// it can observe. Production code always uses the default.
struct WaiterEntry<T = oneshot::Sender<usize>> {
    state: AtomicU8,
    // SAFETY: accessed exactly once by whichever side wins the CAS on `state`.
    tx: UnsafeCell<Option<T>>,
    timestamp: u64,
}

impl<T> WaiterEntry<T> {
    fn new(tx: T, timestamp: u64) -> Self {
        Self {
            state: AtomicU8::new(LIVE),
            tx: UnsafeCell::new(Some(tx)),
            timestamp,
        }
    }

    /// Move the entry from LIVE to `to` (WOKEN or REVOKED) and take its
    /// sender. Only the caller that wins the transition gets `Some`. Each
    /// other caller gets `None` and does not touch the sender.
    fn claim(&self, to: Claim) -> Option<T> {
        self.state
            .compare_exchange(
                LIVE,
                to as u8,
                AtomicOrdering::AcqRel,
                AtomicOrdering::Relaxed,
            )
            .ok()?;
        // SAFETY: no code moves `state` back to LIVE, so the CAS above succeeds
        // for at most one caller in the lifetime of the entry. Only that caller
        // gets to this access.
        self.tx.with_mut(|tx| unsafe { (*tx).take() })
    }
}

// SAFETY: only the CAS winner accesses tx, and the winner can run on any
// thread, so the payload must be Send. No code shares a reference to the
// payload, so Sync is not necessary for the payload. The state atomic and
// timestamp are Sync.
unsafe impl<T: Send> Send for WaiterEntry<T> {}
unsafe impl<T: Send> Sync for WaiterEntry<T> {}

// ---------------------------------------------------------------------------
// Buddy wake internals — per-order state + scoring
// ---------------------------------------------------------------------------

/// Sentinel: no waiters at this order.
const NO_WAITERS_TIMESTAMP: u64 = u64::MAX;

/// Number of consecutive deliveries to one order after which that order goes
/// last in the candidate list.
const MAX_CONSECUTIVE: u32 = 10;

/// Nanosecond bonus per order level for scoring (higher order = looks older).
const ORDER_BONUS_NS: u64 = 50_000; // 50μs per order level

/// Per-waiter depth bonus in nanoseconds.
const DEPTH_BONUS_NS: u64 = 5_000; // 5μs per waiting peer

struct BuddyOrderSlot {
    queue: Mutex<alloc::collections::VecDeque<Arc<WaiterEntry>>>,
    count: AtomicUsize,
    head_timestamp: AtomicU64,
}

impl BuddyOrderSlot {
    fn new() -> Self {
        Self {
            queue: Mutex::new(alloc::collections::VecDeque::new()),
            count: AtomicUsize::new(0),
            head_timestamp: AtomicU64::new(NO_WAITERS_TIMESTAMP),
        }
    }
}

// ---------------------------------------------------------------------------
// NotifyWaiters — implements both Waiter (fixed) and BuddyWaiter (buddy)
// ---------------------------------------------------------------------------

struct FixedOrderSlot {
    notify: Arc<Notify>,
    count: AtomicUsize,
}

/// Per-order waiter system.
///
/// Fixed arenas use a single `Notify`-based FIFO (order 0 only).
/// Buddy arenas use per-order mutex queues with CAS-arbitrated oneshot
/// delivery and age-based scoring (with order and queue-depth bonuses). An
/// order with a streak of deliveries goes last, so that it does not always
/// get its delivery before the other orders.
#[derive(Clone)]
pub struct NotifyWaiters {
    inner: Arc<NotifyWaitersInner>,
}

struct NotifyWaitersInner {
    // Fixed arena path (always has exactly one slot for order 0)
    fixed_slot: FixedOrderSlot,
    // Order zero is available even for fixed-only arenas.
    buddy_orders: Box<[BuddyOrderSlot]>,
    // Packed streak state: upper 32 bits = last_winner order, lower 32 = streak count
    streak_state: AtomicU64,
    // Monotonic clock epoch for timestamps
    epoch: Instant,
}

impl NotifyWaiters {
    /// Create a waiter set with the given number of buddy orders.
    ///
    /// Fixed arenas use `num_orders = 1` (only the fixed slot is used).
    /// Buddy arenas use `num_orders = max_order + 1`. The table has at least
    /// one order and at most [`usize::BITS`], one for each representable
    /// power-of-two block size. Higher orders share the last queue.
    pub fn new(num_orders: usize) -> Self {
        let num_orders = num_orders.clamp(1, usize::BITS as usize);
        let buddy_orders = (0..num_orders).map(|_| BuddyOrderSlot::new()).collect();
        Self {
            inner: Arc::new(NotifyWaitersInner {
                fixed_slot: FixedOrderSlot {
                    notify: Arc::new(Notify::new()),
                    count: AtomicUsize::new(0),
                },
                buddy_orders,
                streak_state: AtomicU64::new(0),
                epoch: Instant::now(),
            }),
        }
    }

    fn now_ns(&self) -> u64 {
        self.inner.epoch.elapsed().as_nanos() as u64
    }
}

/// Upper bound on buddy orders for any valid `usize` address space (`1 << order`
/// must fit in `usize`). Used to score and sort buddy waiter orders strictly on
/// the stack so wake delivery during OOM rollback never allocates.
const MAX_STACK_BUDDY_ORDERS: usize = usize::BITS as usize;

/// Stack-backed list of scored buddy orders returned by
/// `NotifyWaitersInner::score_orders`.
struct ScoredOrders {
    orders: [core::mem::MaybeUninit<usize>; MAX_STACK_BUDDY_ORDERS],
    len: usize,
}

impl ScoredOrders {
    #[inline]
    fn empty() -> Self {
        Self {
            orders: [core::mem::MaybeUninit::uninit(); MAX_STACK_BUDDY_ORDERS],
            len: 0,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[usize] {
        // SAFETY: `score_orders` initializes `orders[0..self.len]` before
        // returning `ScoredOrders`.
        unsafe { core::slice::from_raw_parts(self.orders.as_ptr().cast::<usize>(), self.len) }
    }

    #[cfg(test)]
    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[cfg(test)]
impl<const N: usize> PartialEq<[usize; N]> for ScoredOrders {
    fn eq(&self, other: &[usize; N]) -> bool {
        self.as_slice() == other.as_slice()
    }
}

#[cfg(test)]
impl core::fmt::Debug for ScoredOrders {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_list().entries(self.as_slice()).finish()
    }
}

impl NotifyWaitersInner {
    // -- Buddy wake scoring --

    fn score_orders(&self, freed_order: usize) -> ScoredOrders {
        // `NotifyWaiters::new` clamps `buddy_orders.len()` to `1..=usize::BITS`,
        // so `max < MAX_STACK_BUDDY_ORDERS` always holds.
        let max = freed_order
            .min(self.buddy_orders.len() - 1)
            .min(MAX_STACK_BUDDY_ORDERS - 1);
        let streak = self.streak_state.load(AtomicOrdering::Relaxed);
        let last_winner = (streak >> 32) as usize;
        let streak_count = streak as u32;

        // Keep both stack buffers uninitialized so the common zero-waiter free
        // path avoids zeroing 1.5 KiB on the stack.
        let mut candidates =
            [core::mem::MaybeUninit::<(usize, u64)>::uninit(); MAX_STACK_BUDDY_ORDERS];
        let mut len = 0usize;

        for order in 0..=max {
            let slot = &self.buddy_orders[order];
            // SeqCst on the two loads: the free published its block with a
            // SeqCst write before this scan, and the wait loop has a SeqCst
            // fence between `prepare()` and its allocation retry. These
            // operations have one total order, so this scan and that retry
            // cannot each miss the write of the other side. A registration
            // can rely on a head timestamp that a different thread stored.
            // Each store of the head timestamp is under the queue lock that
            // `prepare()` holds, so that store is also before the fence.
            let count = slot.count.load(Ordering::SeqCst);
            if count == 0 {
                continue;
            }
            let ts = slot.head_timestamp.load(AtomicOrdering::SeqCst);
            if ts == NO_WAITERS_TIMESTAMP {
                continue;
            }

            let effective_age = ts
                .saturating_sub((order as u64).saturating_mul(ORDER_BONUS_NS))
                .saturating_sub((count as u64).saturating_mul(DEPTH_BONUS_NS));

            candidates[len].write((order, effective_age));
            len += 1;
        }

        if len == 0 {
            return ScoredOrders::empty();
        }

        // The order with the streak goes last and keeps its delivery. Without
        // a delivery, its waiter stays parked while the block is free when
        // the waiters of the other orders do not take the block.
        let last = (streak_count >= MAX_CONSECUTIVE).then_some(last_winner);

        // SAFETY: `candidates[0..len]` were all written above.
        let live = unsafe {
            core::slice::from_raw_parts_mut(candidates.as_mut_ptr().cast::<(usize, u64)>(), len)
        };
        // `sort_unstable_by_key` is in-place (zero heap allocation); including
        // `order` as the final tie-breaker preserves deterministic ascending
        // order on equal ages without needing allocating merge sort.
        live.sort_unstable_by_key(|&(order, age)| (last == Some(order), age, order));

        let mut orders = [core::mem::MaybeUninit::uninit(); MAX_STACK_BUDDY_ORDERS];
        for (dst, &(order, _)) in orders.iter_mut().zip(live.iter()) {
            dst.write(order);
        }
        ScoredOrders { orders, len }
    }

    fn update_streak(&self, winner_order: usize) {
        let current = self.streak_state.load(AtomicOrdering::Relaxed);
        let last_winner = (current >> 32) as usize;
        let new = if winner_order == last_winner {
            let streak = (current as u32).saturating_add(1);
            ((winner_order as u64) << 32) | streak as u64
        } else {
            ((winner_order as u64) << 32) | 1u64
        };
        self.streak_state.store(new, AtomicOrdering::Relaxed);
    }

    fn update_head_timestamp(
        &self,
        queue: &alloc::collections::VecDeque<Arc<WaiterEntry>>,
        order: usize,
    ) {
        let slot = &self.buddy_orders[order];
        // Scan past tombstones (WOKEN/REVOKED) to find the first live entry.
        // Without this, a tombstone at front would set NO_WAITERS_TIMESTAMP
        // even when live waiters exist further back, making them invisible
        // to scoring until an unrelated event repairs head state.
        for entry in queue.iter() {
            if entry.state.load(AtomicOrdering::Relaxed) == LIVE {
                slot.head_timestamp
                    .store(entry.timestamp, AtomicOrdering::Release);
                return;
            }
        }
        slot.head_timestamp
            .store(NO_WAITERS_TIMESTAMP, AtomicOrdering::Release);
    }

    fn buddy_wake(&self, freed_order: usize) {
        // See `wake` of the fixed arena: loom needs this fence to see the
        // order that the SeqCst loads in `score_orders` have against the
        // fence in the wait loop.
        #[cfg(loom)]
        fence(Ordering::SeqCst);
        let candidates = self.score_orders(freed_order);

        // Deliver one wake per candidate order. A freed block at order N can
        // serve waiters at multiple lower orders via splitting, so wakes fan
        // out across orders rather than stopping at the first delivery. No
        // candidate order goes without its delivery: the woken waiters can
        // take other blocks, and then the waiter of that order stays parked
        // while this block is free.
        for &order in candidates.as_slice() {
            let mut queue = self.buddy_orders[order]
                .queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // A revoked entry or a failed send belongs to a cancelled
            // registration and is not a delivery. The loop pops each such
            // entry one time only, so the skips cost at most one pop per
            // cancellation.
            while let Some(entry) = queue.pop_front() {
                if entry.state.load(AtomicOrdering::Relaxed) != LIVE {
                    continue;
                }

                if let Some(tx) = entry.claim(Claim::Wake) {
                    self.buddy_orders[order]
                        .count
                        .fetch_sub(1, Ordering::Release);
                    self.update_head_timestamp(&queue, order);
                    drop(queue);

                    if tx.send(freed_order).is_ok() {
                        self.update_streak(order);
                        break;
                    }
                    // A receiver cancellation can occur after the CAS succeeds. Then the
                    // send fails, and the loop retries the same order.
                    queue = self.buddy_orders[order]
                        .queue
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
            }
        }
    }
}

impl NotifyWaiters {
    fn buddy_register(&self, order: usize) -> BuddyRegistration {
        let order = order.min(self.inner.buddy_orders.len() - 1);
        let (tx, rx) = oneshot::channel();
        let timestamp = self.now_ns();
        let entry = Arc::new(WaiterEntry::new(tx, timestamp));

        BuddyRegistration {
            entry: Some(Arc::clone(&entry)),
            rx: Some(rx),
            waiters: Arc::clone(&self.inner),
            order,
            registered: false,
            pending_entry: Some(entry),
        }
    }
}

impl Waiter for NotifyWaiters {
    type Registration = NotifyRegistration;

    fn register(&self) -> NotifyRegistration {
        NotifyRegistration {
            future: self.inner.fixed_slot.notify.clone().notified_owned(),
            inner: Arc::clone(&self.inner),
            registered: false,
            woken: false,
        }
    }

    fn wake(&self) {
        // Loom gives a SeqCst load the guarantees of an Acquire load only, so
        // it cannot see the order that the load below has against the fence
        // in the wait loop. This fence gives the model the same order.
        #[cfg(loom)]
        fence(Ordering::SeqCst);
        // SeqCst: the free published its slot with a SeqCst write before this
        // load, and the wait loop has a SeqCst fence between `prepare()` and
        // its allocation retry. These operations have one total order, so
        // this load and that retry cannot each miss the write of the other
        // side.
        if self.inner.fixed_slot.count.load(Ordering::SeqCst) > 0 {
            self.inner.fixed_slot.notify.notify_one();
        }
    }
}

impl BuddyWaiter for NotifyWaiters {
    type Registration = BuddyRegistration;

    fn register(&self, order: usize) -> BuddyRegistration {
        self.buddy_register(order)
    }

    fn wake(&self, freed_order: usize) {
        self.inner.buddy_wake(freed_order);
    }
}

// ---------------------------------------------------------------------------
// NotifyRegistration: fixed arena path (Notify-based FIFO)
// ---------------------------------------------------------------------------

/// Registration future for fixed arena [`NotifyWaiters`].
pub struct NotifyRegistration {
    future: OwnedNotified,
    inner: Arc<NotifyWaitersInner>,
    registered: bool,
    woken: bool,
}

impl WaitRegistration for NotifyRegistration {
    fn prepare(self: Pin<&mut Self>) {
        // SAFETY: `future` is pinned structurally and never moved; the other
        // fields are Unpin.
        let this = unsafe { self.get_unchecked_mut() };
        // SAFETY: `this.future` is structurally pinned inside `self`.
        let future = unsafe { Pin::new_unchecked(&mut this.future) };
        let _ = future.enable();
        if !this.registered {
            this.inner.fixed_slot.count.fetch_add(1, Ordering::Release);
            this.registered = true;
        }
    }

    fn revoke(self: Pin<&mut Self>) {
        // SAFETY: only Unpin flag fields are mutated; `future` is not moved.
        let this = unsafe { self.get_unchecked_mut() };
        if this.registered {
            this.inner.fixed_slot.count.fetch_sub(1, Ordering::Release);
            this.registered = false;
        }
        this.woken = false;
    }

    fn consume(self: Pin<&mut Self>) {
        // SAFETY: this write clears the wake flag and does not move the pinned
        // notification.
        unsafe { self.get_unchecked_mut() }.woken = false;
    }
}

impl Future for NotifyRegistration {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        // SAFETY: `future` is polled in place through a structural Pin; the
        // other fields are Unpin.
        let this = unsafe { self.get_unchecked_mut() };
        // SAFETY: `this.future` is structurally pinned inside `self`.
        let poll = unsafe { Pin::new_unchecked(&mut this.future) }.poll(cx);
        if poll.is_ready() {
            if this.registered {
                this.inner.fixed_slot.count.fetch_sub(1, Ordering::Release);
                this.registered = false;
            }
            this.woken = true;
        }
        poll
    }
}

impl Drop for NotifyRegistration {
    fn drop(&mut self) {
        if self.registered {
            self.inner.fixed_slot.count.fetch_sub(1, Ordering::Release);
        }
        // A completed Notify future cannot forward its permit on cancellation. If
        // the drop occurs before the retry handles the wake, the drop forwards the
        // permit. The drop does not forward when no other waiter exists, because
        // `notify_one` then stores a stale permit.
        if self.woken && self.inner.fixed_slot.count.load(Ordering::Acquire) > 0 {
            self.inner.fixed_slot.notify.notify_one();
        }
    }
}

// ---------------------------------------------------------------------------
// BuddyRegistration — buddy arena path (CAS + oneshot)
// ---------------------------------------------------------------------------

/// Registration future for buddy arena [`NotifyWaiters`].
pub struct BuddyRegistration {
    entry: Option<Arc<WaiterEntry>>,
    rx: Option<oneshot::Receiver<usize>>,
    waiters: Arc<NotifyWaitersInner>,
    order: usize,
    registered: bool,
    // Entry waiting to be pushed into queue on prepare()
    pending_entry: Option<Arc<WaiterEntry>>,
}

impl BuddyRegistration {
    fn cancel(&mut self) {
        if !self.registered {
            return;
        }
        self.registered = false;
        let Some(entry) = &self.entry else {
            return;
        };
        // This path takes no queue lock, so the revoked entry stays in the
        // queue and the head timestamp does not change. A subsequent prepare
        // or wake on this order removes the entry. Each of them has the lock
        // for its own work.
        if let Some(tx) = entry.claim(Claim::Revoke) {
            self.waiters.buddy_orders[self.order]
                .count
                .fetch_sub(1, Ordering::Release);
            // The sender drop closes the channel, and that can invoke a waker
            // that reads the count.
            drop(tx);
        }
    }
}

impl WaitRegistration for BuddyRegistration {
    fn prepare(self: Pin<&mut Self>) {
        let this = unsafe { self.get_unchecked_mut() };
        if !this.registered
            && let Some(entry) = this.pending_entry.take()
        {
            let slot = &this.waiters.buddy_orders[this.order];
            let mut queue = slot
                .queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // Cancellation takes no lock, so it leaves revoked entries in the
            // queue. This path removes the revoked entries at the head, one
            // pop for each, and stores the head timestamp. A pop drops no
            // sender. The cancellation that revokes an entry takes its sender.
            while queue
                .front()
                .is_some_and(|head| head.state.load(AtomicOrdering::Relaxed) != LIVE)
            {
                queue.pop_front();
            }
            queue.push_back(entry);
            slot.count.fetch_add(1, Ordering::Release);
            this.waiters.update_head_timestamp(&queue, this.order);
            this.registered = true;
        }
    }

    fn revoke(self: Pin<&mut Self>) {
        let this = unsafe { self.get_unchecked_mut() };
        this.cancel();
    }
}

impl Future for BuddyRegistration {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = unsafe { self.get_unchecked_mut() };
        if let Some(rx) = &mut this.rx {
            match Pin::new(rx).poll(cx) {
                Poll::Ready(_) => {
                    this.rx = None;
                    this.registered = false;
                    Poll::Ready(())
                }
                Poll::Pending => Poll::Pending,
            }
        } else {
            Poll::Ready(())
        }
    }
}

impl Drop for BuddyRegistration {
    fn drop(&mut self) {
        self.cancel();

        // A wake delivered but never polled (task cancelled between the
        // oneshot firing and its next poll, or an allocation that succeeded
        // without observing the delivery) would otherwise be swallowed,
        // stalling the remaining waiters until an unrelated free. Recover it
        // from the receiver and hand it onward. This propagates transitively
        // through a chain of cancelled waiters until it reaches a live one,
        // and it converges: a woken waiter that runs its retry drains the
        // receiver in poll, and a failed retry deliberately does NOT
        // re-broadcast. The failure proves the block is gone (buddy_wake
        // already fans out across candidate orders at free time), and
        // re-broadcasting from re-registering waiters turns one free into a
        // perpetual wake storm under saturation.
        if let Some(freed) = self.rx.take().and_then(|mut rx| take_unused_wake(&mut rx)) {
            self.waiters.buddy_wake(freed);
        }
    }
}

/// Takes a wake that a registration got and did not use.
///
/// `close()` comes before `try_recv()`. Without it, a send can complete after
/// `try_recv()` finds no value and before the receiver drops. That send
/// succeeds, the receiver drop discards the value, and no code forwards the
/// wake. After `close()`, a send that is not complete fails, and the wake loop
/// continues with the next entry. A value that is already in the channel stays
/// readable.
fn take_unused_wake(rx: &mut oneshot::Receiver<usize>) -> Option<usize> {
    rx.close();
    rx.try_recv().ok()
}

// ---------------------------------------------------------------------------
// Allocation loops
// ---------------------------------------------------------------------------

pub(crate) async fn allocate_with_waiter<W, T, F>(waiters: &W, mut try_allocate: F) -> T
where
    W: Waiter,
    F: FnMut() -> Option<T>,
{
    loop {
        let registration = waiters.register();
        tokio::pin!(registration);
        registration.as_mut().prepare();
        // The retry below reads the free bitmap after `prepare()` wrote the
        // registration. A free writes the bitmap and then reads the
        // registration. Without a total order between the two sides, each
        // read can miss the write of the other side: the task parks while a
        // slot is free, and no wake comes.
        fence(Ordering::SeqCst);
        if let Some(value) = try_allocate() {
            registration.as_mut().revoke();
            return value;
        }
        registration.as_mut().await;
        let value = try_allocate();
        registration.as_mut().consume();
        if let Some(value) = value {
            return value;
        }
    }
}

pub(crate) async fn allocate_with_waiter_counted<W, T, F>(
    waiters: &W,
    waiting: &AtomicUsize,
    mut try_allocate: F,
) -> T
where
    W: Waiter,
    F: FnMut() -> Option<T>,
{
    // Uncontended fast path avoids touching `waiting` or registering.
    if let Some(value) = try_allocate() {
        return value;
    }
    loop {
        let registration = waiters.register();
        tokio::pin!(registration);
        let _waiting = WaitingGuard::new(waiting);
        registration.as_mut().prepare();
        // Pair with `AtomicBitmap::free` (SeqCst), `wake_for_expand`, and
        // `wake_on_provision_abort` so neither frees nor ring transitions can
        // miss a parking waiter.
        fence(Ordering::SeqCst);
        if let Some(value) = try_allocate() {
            registration.as_mut().revoke();
            return value;
        }
        registration.as_mut().await;
        let value = try_allocate();
        registration.as_mut().consume();
        if let Some(value) = value {
            return value;
        }
    }
}

/// Counts one allocation call in `waiting` for the time that the call can be
/// parked.
struct WaitingGuard<'a>(&'a AtomicUsize);

impl<'a> WaitingGuard<'a> {
    fn new(waiting: &'a AtomicUsize) -> Self {
        waiting.fetch_add(1, Ordering::Release);
        Self(waiting)
    }
}

impl Drop for WaitingGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

/// `waiting` is the count that a split of the arena reads to know if it must
/// wake.
pub(crate) async fn allocate_with_buddy_waiter<W, T, F>(
    waiters: &W,
    waiting: &AtomicUsize,
    order: usize,
    mut try_allocate: F,
) -> T
where
    W: BuddyWaiter,
    F: FnMut() -> Option<T>,
{
    loop {
        // This attempt keeps a request that finds a free block off the waiter
        // queue. A registration costs a channel, an entry and the queue lock.
        if let Some(value) = try_allocate() {
            return value;
        }
        let registration = waiters.register(order);
        tokio::pin!(registration);
        // The guard does not span the attempt above. Thus the split of a
        // call that gets its block there does not wake for this call.
        let _waiting = WaitingGuard::new(waiting);
        registration.as_mut().prepare();
        // See `allocate_with_waiter`: the fence gives the registration and
        // the retry one total order with the publish and the scan of a free.
        // The count in `waiting` and the read of a split have the same order.
        fence(Ordering::SeqCst);
        if let Some(value) = try_allocate() {
            registration.as_mut().revoke();
            return value;
        }
        registration.await;
    }
}

// ---------------------------------------------------------------------------
// AsyncFixedArena
// ---------------------------------------------------------------------------

/// Async-capable wrapper around [`FixedArena`].
///
/// Created via
/// [`FixedArenaBuilder::build_async()`](crate::FixedArenaBuilder::build_async).
/// [`allocate_async()`](AsyncFixedArena::allocate_async) parks until a slot
/// becomes available. Sync methods remain accessible through
/// `Deref<Target = FixedArena>`.
#[derive(Clone)]
pub struct AsyncFixedArena<W = NotifyWaiters> {
    inner: FixedArena,
    waiters: Arc<W>,
}

impl<W> AsyncFixedArena<W> {
    pub(crate) fn new(inner: FixedArena, waiters: Arc<W>) -> Self {
        Self { inner, waiters }
    }
}

impl<W: Waiter> AsyncFixedArena<W> {
    /// Allocate a buffer, waiting asynchronously if the arena is full.
    ///
    /// Returns once a slot becomes available. The bitmap is the source
    /// of truth; notifications are hints to retry.
    pub async fn allocate_async(&self) -> Buffer {
        allocate_with_waiter(self.waiters.as_ref(), || self.inner.allocate().ok()).await
    }
}

impl<W> Deref for AsyncFixedArena<W> {
    type Target = FixedArena;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<W> fmt::Debug for AsyncFixedArena<W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsyncFixedArena")
            .field("inner", &self.inner)
            .finish()
    }
}

// ---------------------------------------------------------------------------
// AsyncBuddyArena
// ---------------------------------------------------------------------------

/// Async-capable wrapper around [`BuddyArena`].
///
/// Created via
/// [`BuddyArenaBuilder::build_async()`](crate::BuddyArenaBuilder::build_async).
/// [`allocate_async()`](AsyncBuddyArena::allocate_async) parks until a
/// large-enough block becomes available. Sync methods remain accessible
/// through `Deref<Target = BuddyArena>`.
#[derive(Clone)]
pub struct AsyncBuddyArena<W = NotifyWaiters> {
    inner: BuddyArena,
    waiters: Arc<W>,
}

impl<W> AsyncBuddyArena<W> {
    pub(crate) fn new(inner: BuddyArena, waiters: Arc<W>) -> Self {
        Self { inner, waiters }
    }
}

impl<W: BuddyWaiter> AsyncBuddyArena<W> {
    /// Allocate a buffer, waiting asynchronously if the arena is full.
    ///
    /// The buddy bitmaps remain the source of truth; notifications are hints
    /// to retry after free or coalesce publishes a usable block.
    ///
    /// Returns [`AllocError::RequestTooLarge`](crate::AllocError::RequestTooLarge)
    /// immediately when `len` exceeds the arena's total capacity: no free or
    /// coalesce could ever satisfy it, so waiting would never return.
    pub async fn allocate_async(
        &self,
        len: core::num::NonZeroUsize,
    ) -> Result<Buffer, crate::AllocError> {
        // A request no block can ever satisfy must fail fast; parking would wait
        // forever. Defer to the sync path, which records the failure and returns
        // `RequestTooLarge`. Only transient `ArenaFull` is worth waiting on.
        let order = match self.order_for_request(len.get()) {
            Some(order) => order,
            None => return self.inner.allocate(len),
        };
        Ok(allocate_with_buddy_waiter(
            self.waiters.as_ref(),
            &self.inner.inner.waiting,
            order,
            || self.inner.allocate(len).ok(),
        )
        .await)
    }
}

impl<W> Deref for AsyncBuddyArena<W> {
    type Target = BuddyArena;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<W> fmt::Debug for AsyncBuddyArena<W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsyncBuddyArena")
            .field("inner", &self.inner)
            .finish()
    }
}

// ---------------------------------------------------------------------------
// AsyncElasticFixedArena
// ---------------------------------------------------------------------------

/// Async-capable wrapper around [`ElasticFixedArena`](crate::ElasticFixedArena).
///
/// Created via
/// [`ElasticFixedArenaBuilder::build_async()`](crate::ElasticFixedArenaBuilder::build_async).
/// [`allocate_async()`](AsyncElasticFixedArena::allocate_async) probes open
/// rings, expands up to `max_rings` on utilization or exhaustion, and only
/// parks on the shared waiter once all configured rings are full (or while
/// provisioning is in flight). Sync methods remain accessible through
/// `Deref<Target = ElasticFixedArena>`.
pub struct AsyncElasticFixedArena<W = NotifyWaiters> {
    inner: crate::ElasticFixedArena,
    waiters: Arc<W>,
}

impl<W> AsyncElasticFixedArena<W> {
    pub(crate) fn new(inner: crate::ElasticFixedArena, waiters: Arc<W>) -> Self {
        Self { inner, waiters }
    }
}

impl<W: Waiter> AsyncElasticFixedArena<W> {
    /// Allocate a buffer, expanding rings up to `max_rings` and waiting
    /// asynchronously only if all rings are full or provisioning is in flight.
    ///
    /// Returns once a slot becomes available. The ring bitmaps remain the
    /// source of truth; notifications from releases and ring expansions are
    /// hints to retry.
    pub async fn allocate_async(&self) -> Buffer {
        allocate_with_waiter_counted(self.waiters.as_ref(), self.inner.waiting(), || {
            self.inner.allocate().ok()
        })
        .await
    }
}

// Manual `Clone` avoids adding a `W: Clone` bound that would otherwise cause
// `.clone()` to resolve through `Deref` to `ElasticFixedArena`.
impl<W> Clone for AsyncElasticFixedArena<W> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            waiters: Arc::clone(&self.waiters),
        }
    }
}

impl<W> Deref for AsyncElasticFixedArena<W> {
    type Target = crate::ElasticFixedArena;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<W> fmt::Debug for AsyncElasticFixedArena<W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsyncElasticFixedArena")
            .field("inner", &self.inner)
            .finish()
    }
}

// ---------------------------------------------------------------------------
// AsyncElasticBuddyArena
// ---------------------------------------------------------------------------

/// Async-capable wrapper around [`ElasticBuddyArena`](crate::ElasticBuddyArena).
///
/// Created via
/// [`ElasticBuddyArenaBuilder::build_async()`](crate::ElasticBuddyArenaBuilder::build_async).
/// [`allocate_async()`](AsyncElasticBuddyArena::allocate_async) probes open
/// rings, expands up to `max_rings` on utilization or fragmentation, and only
/// parks on the shared per-order waiter once no ring can satisfy the request.
/// Requests larger than [`ElasticBuddyArena::max_ring_size()`](crate::ElasticBuddyArena::max_ring_size)
/// fail fast with [`AllocError::RequestTooLarge`](crate::AllocError::RequestTooLarge).
/// Sync methods remain accessible through `Deref<Target = ElasticBuddyArena>`.
pub struct AsyncElasticBuddyArena<W = NotifyWaiters> {
    inner: crate::ElasticBuddyArena,
    waiters: Arc<W>,
}

impl<W> AsyncElasticBuddyArena<W> {
    pub(crate) fn new(inner: crate::ElasticBuddyArena, waiters: Arc<W>) -> Self {
        Self { inner, waiters }
    }
}

impl<W: BuddyWaiter> AsyncElasticBuddyArena<W> {
    /// Allocate a buffer of at least `len` bytes, expanding rings up to
    /// `max_rings` and waiting asynchronously only if all rings are full or
    /// fragmented for the requested order.
    ///
    /// Returns [`AllocError::RequestTooLarge`](crate::AllocError::RequestTooLarge)
    /// immediately when `len` exceeds the largest configured ring size: no free
    /// or expansion could ever satisfy it.
    pub async fn allocate_async(
        &self,
        len: core::num::NonZeroUsize,
    ) -> Result<Buffer, crate::AllocError> {
        let Some(order) = self.inner.order_for_max_ring(len.get()) else {
            return self.inner.allocate(len);
        };
        Ok(
            allocate_with_buddy_waiter(self.waiters.as_ref(), self.inner.waiting(), order, || {
                self.inner.allocate(len).ok()
            })
            .await,
        )
    }
}

// Same reason as `AsyncElasticFixedArena`.
impl<W> Clone for AsyncElasticBuddyArena<W> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            waiters: Arc::clone(&self.waiters),
        }
    }
}

impl<W> Deref for AsyncElasticBuddyArena<W> {
    type Target = crate::ElasticBuddyArena;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<W> fmt::Debug for AsyncElasticBuddyArena<W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsyncElasticBuddyArena")
            .field("inner", &self.inner)
            .finish()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use alloc::sync::Arc;
    use alloc::vec::Vec;
    use core::num::NonZeroUsize;
    use core::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
    use std::task::{Wake, Waker};

    use bytes::BufMut;
    use tokio::time::{Duration, timeout};

    use crate::BuddyArena;
    use crate::BuddyGeometry;
    use crate::FixedArena;

    use super::*;

    #[cfg(not(loom))]
    #[test]
    fn waiter_order_counts_are_bounded_and_deliver_wakes() {
        let max = usize::BITS as usize;
        for (requested, count) in [
            (0, 1),
            (1, 1),
            (3, 3),
            (max, max),
            (max + 1, max),
            (1_000_000, max),
            (usize::MAX, max),
        ] {
            let waiters = NotifyWaiters::new(requested);
            assert_eq!(waiters.inner.buddy_orders.len(), count);
            let mut reg = Box::pin(waiters.buddy_register(usize::MAX));
            reg.as_mut().prepare();
            waiters.inner.buddy_wake(count - 1);
            assert_eq!(reg.rx.as_mut().unwrap().try_recv(), Ok(count - 1));
        }
    }

    #[cfg(not(loom))]
    #[test]
    fn poisoned_queue_still_delivers_to_existing_and_new_waiters() {
        let waiters = NotifyWaiters::new(1);
        let mut first = Box::pin(waiters.buddy_register(0));
        first.as_mut().prepare();
        let slot = &waiters.inner.buddy_orders[0];
        std::thread::scope(|scope| {
            let poison = scope.spawn(|| {
                let _guard = slot.queue.lock().unwrap();
                panic!("poison the buddy order queue");
            });
            assert!(poison.join().is_err());
        });
        let mut closed = Box::pin(waiters.buddy_register(0));
        closed.as_mut().prepare();
        let mut second = Box::pin(waiters.buddy_register(0));
        second.as_mut().prepare();

        waiters.inner.buddy_wake(0);
        assert_eq!(first.rx.as_mut().unwrap().try_recv(), Ok(0));

        // Drop the receiver while the entry is still LIVE so buddy_wake claims
        // it, observes a failed send, and re-acquires the poisoned queue lock.
        closed.rx = None;
        waiters.inner.buddy_wake(0);
        assert_eq!(second.rx.as_mut().unwrap().try_recv(), Ok(0));
        assert_eq!(slot.count.load(Ordering::Acquire), 0);
    }

    #[cfg(not(loom))]
    #[test]
    fn spill_releases_once_when_a_custom_waiter_unwinds() {
        struct PanickingWaiter(NotifyWaiters);

        impl Waiter for PanickingWaiter {
            type Registration = NotifyRegistration;

            fn register(&self) -> Self::Registration {
                Waiter::register(&self.0)
            }

            fn wake(&self) {
                panic!("custom wake failed");
            }
        }

        let arena = FixedArena::with_slot_capacity(NonZeroUsize::MIN, NonZeroUsize::MIN)
            .auto_spill()
            .build_async_with(PanickingWaiter(NotifyWaiters::new(1)))
            .unwrap();
        let mut buf = arena.allocate().unwrap();
        buf.put_slice(b"a");
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| buf.put_slice(b"b")));
        assert!(result.is_err());
        assert!(buf.is_spilled());
        assert_eq!(buf.freeze().as_ref(), b"a");
        assert_eq!(arena.metrics().frees, 1);
    }

    // -- CountingWaiters: implements Waiter (fixed) and BuddyWaiter (buddy) --

    #[derive(Clone)]
    struct CountingWaiters {
        inner: NotifyWaiters,
        registrations: Arc<AtomicUsize>,
        wakes: Arc<AtomicUsize>,
    }

    impl CountingWaiters {
        fn new(num_orders: usize) -> Self {
            Self {
                inner: NotifyWaiters::new(num_orders),
                registrations: Arc::new(AtomicUsize::new(0)),
                wakes: Arc::new(AtomicUsize::new(0)),
            }
        }

        fn registrations(&self) -> usize {
            self.registrations.load(AtomicOrdering::Relaxed)
        }

        fn wakes(&self) -> usize {
            self.wakes.load(AtomicOrdering::Relaxed)
        }

        async fn wait_for_registrations(&self, n: usize) {
            while self.registrations() < n {
                tokio::task::yield_now().await;
            }
        }
    }

    // Wrapper to project through to the correct inner registration type
    struct CountingFixedRegistration {
        inner: NotifyRegistration,
    }

    struct CountingBuddyRegistration {
        inner: BuddyRegistration,
    }

    impl Waiter for CountingWaiters {
        type Registration = CountingFixedRegistration;

        fn register(&self) -> Self::Registration {
            self.registrations.fetch_add(1, AtomicOrdering::Relaxed);
            CountingFixedRegistration {
                inner: Waiter::register(&self.inner),
            }
        }

        fn wake(&self) {
            self.wakes.fetch_add(1, AtomicOrdering::Relaxed);
            Waiter::wake(&self.inner);
        }
    }

    impl BuddyWaiter for CountingWaiters {
        type Registration = CountingBuddyRegistration;

        fn register(&self, order: usize) -> Self::Registration {
            self.registrations.fetch_add(1, AtomicOrdering::Relaxed);
            CountingBuddyRegistration {
                inner: BuddyWaiter::register(&self.inner, order),
            }
        }

        fn wake(&self, freed_order: usize) {
            self.wakes.fetch_add(1, AtomicOrdering::Relaxed);
            BuddyWaiter::wake(&self.inner, freed_order);
        }
    }

    impl WaitRegistration for CountingFixedRegistration {
        fn prepare(self: Pin<&mut Self>) {
            unsafe { self.map_unchecked_mut(|this| &mut this.inner) }.prepare();
        }

        fn revoke(self: Pin<&mut Self>) {
            unsafe { self.map_unchecked_mut(|this| &mut this.inner) }.revoke();
        }

        fn consume(self: Pin<&mut Self>) {
            unsafe { self.map_unchecked_mut(|this| &mut this.inner) }.consume();
        }
    }

    impl Future for CountingFixedRegistration {
        type Output = ();

        fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
            unsafe { self.map_unchecked_mut(|this| &mut this.inner) }.poll(cx)
        }
    }

    impl WaitRegistration for CountingBuddyRegistration {
        fn prepare(self: Pin<&mut Self>) {
            unsafe { self.map_unchecked_mut(|this| &mut this.inner) }.prepare();
        }

        fn revoke(self: Pin<&mut Self>) {
            unsafe { self.map_unchecked_mut(|this| &mut this.inner) }.revoke();
        }
    }

    impl Future for CountingBuddyRegistration {
        type Output = ();

        fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
            unsafe { self.map_unchecked_mut(|this| &mut this.inner) }.poll(cx)
        }
    }

    // -- Fixed arena tests --

    #[derive(Default)]
    struct WakeCounter(AtomicUsize);

    impl WakeCounter {
        fn count(&self) -> usize {
            self.0.load(AtomicOrdering::Relaxed)
        }
    }

    impl Wake for WakeCounter {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            self.0.fetch_add(1, AtomicOrdering::Relaxed);
        }
    }

    #[cfg(not(loom))]
    #[test]
    fn fixed_failed_wake_retry_does_not_rebroadcast() {
        let waiters = CountingWaiters::new(1);
        let arena = FixedArena::with_slot_capacity(
            NonZeroUsize::new(1).unwrap(),
            NonZeroUsize::new(32).unwrap(),
        )
        .build_async_with(waiters.clone())
        .unwrap();
        let held = arena.allocate().unwrap();
        let attempts = AtomicUsize::new(0);
        let allocate = || {
            allocate_with_waiter(&waiters, || {
                let attempt = attempts.fetch_add(1, AtomicOrdering::Relaxed);
                // The assert limits the work in one poll, so a self-wake loop fails quickly.
                assert!(attempt < 32, "allocation retry budget exhausted");
                arena.allocate().ok()
            })
        };
        let mut first = Box::pin(allocate());
        let mut second = Box::pin(allocate());
        let wakes = Arc::new(WakeCounter::default());
        let waker = Waker::from(Arc::clone(&wakes));
        let mut cx = Context::from_waker(&waker);
        assert!(first.as_mut().poll(&mut cx).is_pending());
        assert!(second.as_mut().poll(&mut cx).is_pending());
        assert_eq!(attempts.load(AtomicOrdering::Relaxed), 2);

        drop(held);
        let stolen = arena.allocate().unwrap();
        assert_eq!(wakes.count(), 1);
        for _ in 0..8 {
            assert!(first.as_mut().poll(&mut cx).is_pending());
            assert!(second.as_mut().poll(&mut cx).is_pending());
        }
        assert!(
            attempts.load(AtomicOrdering::Relaxed) <= 4,
            "one stolen slot caused {} allocation attempts",
            attempts.load(AtomicOrdering::Relaxed)
        );
        assert_eq!(wakes.count(), 1, "handled wake reached a parked peer");

        drop(stolen);
        let Poll::Ready(buffer) = second.as_mut().poll(&mut cx) else {
            panic!("oldest waiter did not receive the next free slot");
        };
        drop(buffer);
        let Poll::Ready(buffer) = first.as_mut().poll(&mut cx) else {
            panic!("re-registered waiter did not receive the following free slot");
        };
        drop(buffer);
        assert_eq!(
            waiters.inner.inner.fixed_slot.count.load(Ordering::Acquire),
            0
        );
    }

    #[cfg(not(loom))]
    #[test]
    fn fixed_successful_wake_retry_consumes_registration() {
        let waiters = CountingWaiters::new(1);
        let arena = FixedArena::with_slot_capacity(
            NonZeroUsize::new(1).unwrap(),
            NonZeroUsize::new(32).unwrap(),
        )
        .build_async_with(waiters.clone())
        .unwrap();
        let held = arena.allocate().unwrap();
        let mut first = Box::pin(arena.allocate_async());
        let mut second = Box::pin(arena.allocate_async());
        let wakes = Arc::new(WakeCounter::default());
        let waker = Waker::from(Arc::clone(&wakes));
        let mut cx = Context::from_waker(&waker);
        assert!(first.as_mut().poll(&mut cx).is_pending());
        assert!(second.as_mut().poll(&mut cx).is_pending());

        drop(held);
        let Poll::Ready(buffer) = first.as_mut().poll(&mut cx) else {
            panic!("woken waiter did not allocate the free slot");
        };
        assert_eq!(wakes.count(), 1, "successful retry re-broadcast its wake");
        assert_eq!(
            waiters.registrations(),
            2,
            "retry replaced its registration"
        );
        assert!(second.as_mut().poll(&mut cx).is_pending());

        drop(buffer);
        assert_eq!(wakes.count(), 2);
        assert!(second.as_mut().poll(&mut cx).is_ready());
        assert_eq!(
            waiters.inner.inner.fixed_slot.count.load(Ordering::Acquire),
            0
        );
    }

    #[cfg(not(loom))]
    #[test]
    fn fixed_cancelled_wake_propagates_before_and_after_poll() {
        for observe_wake in [false, true] {
            let waiters = NotifyWaiters::new(1);
            let mut first = Box::pin(Waiter::register(&waiters));
            let mut second = Box::pin(Waiter::register(&waiters));
            let mut third = Box::pin(Waiter::register(&waiters));
            let wakes = Arc::new(WakeCounter::default());
            let waker = Waker::from(Arc::clone(&wakes));
            let mut cx = Context::from_waker(&waker);
            for registration in [&mut first, &mut second, &mut third] {
                registration.as_mut().prepare();
                assert!(registration.as_mut().poll(&mut cx).is_pending());
            }

            Waiter::wake(&waiters);
            if observe_wake {
                assert!(first.as_mut().poll(&mut cx).is_ready());
            }
            drop(first);
            drop(second);
            assert!(third.as_mut().poll(&mut cx).is_ready());
            assert_eq!(wakes.count(), 3, "cancelled chain lost its wake");
            drop(third);
            assert_eq!(waiters.inner.fixed_slot.count.load(Ordering::Acquire), 0);

            let mut next = Box::pin(Waiter::register(&waiters));
            next.as_mut().prepare();
            assert!(next.as_mut().poll(&mut cx).is_pending());
        }
    }

    #[test]
    fn fixed_custom_registration_revoke_only_before_completion() {
        struct CustomWaiter;

        struct CustomRegistration {
            polls: usize,
        }

        impl Waiter for CustomWaiter {
            type Registration = CustomRegistration;

            fn register(&self) -> Self::Registration {
                CustomRegistration { polls: 0 }
            }

            fn wake(&self) {}
        }

        impl WaitRegistration for CustomRegistration {
            fn prepare(self: Pin<&mut Self>) {}

            fn revoke(self: Pin<&mut Self>) {
                assert!(self.polls < 2, "revoke called after completion");
            }
        }

        impl Future for CustomRegistration {
            type Output = ();

            fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
                self.polls += 1;
                if self.polls == 1 {
                    cx.waker().wake_by_ref();
                    Poll::Pending
                } else {
                    Poll::Ready(())
                }
            }
        }

        for successful_attempt in [1, 2, 4] {
            let mut attempts = 0;
            let mut allocation = Box::pin(allocate_with_waiter(&CustomWaiter, || {
                attempts += 1;
                assert!(attempts <= successful_attempt, "retry budget exhausted");
                (attempts == successful_attempt).then_some(())
            }));
            let mut cx = Context::from_waker(Waker::noop());
            let mut completed = false;
            for _ in 0..4 {
                if allocation.as_mut().poll(&mut cx).is_ready() {
                    completed = true;
                    break;
                }
            }
            assert!(completed, "custom registration did not complete");
        }
    }

    #[tokio::test]
    async fn allocate_async_basic() {
        let arena = FixedArena::with_slot_capacity(
            NonZeroUsize::new(1).unwrap(),
            NonZeroUsize::new(32).unwrap(),
        )
        .build_async()
        .unwrap();
        let mut buf = arena.allocate_async().await;
        buf.put_slice(b"data");
        let bytes = buf.freeze();
        drop(bytes);
        let _buf2 = arena.allocate_async().await;
    }

    #[tokio::test]
    async fn allocate_async_waits_then_succeeds() {
        let waiters = CountingWaiters::new(1);
        let arena = Arc::new(
            FixedArena::with_slot_capacity(
                NonZeroUsize::new(1).unwrap(),
                NonZeroUsize::new(32).unwrap(),
            )
            .build_async_with(waiters.clone())
            .unwrap(),
        );
        let mut buf = arena.allocate_async().await;
        buf.put_slice(b"blocking");
        let bytes = buf.freeze();
        let baseline = waiters.registrations();
        let arena2 = Arc::clone(&arena);
        let handle = tokio::spawn(async move {
            let buf = arena2.allocate_async().await;
            buf.capacity()
        });
        waiters.wait_for_registrations(baseline + 1).await;
        drop(bytes);
        let cap = timeout(Duration::from_secs(2), handle)
            .await
            .expect("should not timeout")
            .expect("task should not panic");
        assert_eq!(cap, 32);
    }

    #[tokio::test]
    async fn sync_allocate_still_fast_fails() {
        let arena = FixedArena::with_slot_capacity(
            NonZeroUsize::new(1).unwrap(),
            NonZeroUsize::new(32).unwrap(),
        )
        .build_async()
        .unwrap();
        let _buf = arena.allocate().unwrap();
        let err = arena.allocate().unwrap_err();
        assert_eq!(err, crate::AllocError::ArenaFull);
    }

    #[tokio::test]
    async fn multiple_waiters_all_served() {
        let waiters = CountingWaiters::new(1);
        let arena = Arc::new(
            FixedArena::with_slot_capacity(
                NonZeroUsize::new(2).unwrap(),
                NonZeroUsize::new(32).unwrap(),
            )
            .build_async_with(waiters.clone())
            .unwrap(),
        );
        let buf1 = arena.allocate().unwrap();
        let buf2 = arena.allocate().unwrap();
        let baseline = waiters.registrations();
        let a1 = Arc::clone(&arena);
        let h1 = tokio::spawn(async move { a1.allocate_async().await.capacity() });
        let a2 = Arc::clone(&arena);
        let h2 = tokio::spawn(async move { a2.allocate_async().await.capacity() });
        waiters.wait_for_registrations(baseline + 2).await;
        drop(buf1);
        drop(buf2);
        let (r1, r2) = tokio::join!(
            timeout(Duration::from_secs(2), h1),
            timeout(Duration::from_secs(2), h2),
        );
        assert_eq!(r1.unwrap().unwrap(), 32);
        assert_eq!(r2.unwrap().unwrap(), 32);
    }

    #[tokio::test]
    async fn deref_exposes_sync_methods() {
        let arena = FixedArena::with_slot_capacity(
            NonZeroUsize::new(4).unwrap(),
            NonZeroUsize::new(64).unwrap(),
        )
        .build_async()
        .unwrap();
        assert_eq!(arena.slot_count(), 4);
        assert_eq!(arena.slot_capacity(), 64);
    }

    #[tokio::test]
    async fn fixed_cancellation_no_leak() {
        let waiters = CountingWaiters::new(1);
        let arena = Arc::new(
            FixedArena::with_slot_capacity(
                NonZeroUsize::new(1).unwrap(),
                NonZeroUsize::new(32).unwrap(),
            )
            .build_async_with(waiters.clone())
            .unwrap(),
        );
        let buf = arena.allocate().unwrap();

        let baseline = waiters.registrations();
        let arena2 = Arc::clone(&arena);
        let handle = tokio::spawn(async move { arena2.allocate_async().await });
        waiters.wait_for_registrations(baseline + 1).await;
        handle.abort();
        let _ = handle.await;

        drop(buf);
        let _buf2 = arena.allocate().unwrap();
    }

    /// A woken registration that is dropped without allocating must propagate
    /// the wake to the next waiter. Without this, the Notify permit is consumed
    /// and the second waiter stalls forever.
    #[tokio::test(flavor = "current_thread")]
    async fn fixed_woken_drop_propagates_to_next_waiter() {
        let waiters = Arc::new(NotifyWaiters::new(1));

        let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<()>();

        // Task A: registers, gets woken, then drops registration without
        // allocating — simulates a cancelled task that consumed the permit.
        let w = Arc::clone(&waiters);
        let h_a = tokio::spawn(async move {
            let reg = Waiter::register(&*w);
            tokio::pin!(reg);
            reg.as_mut().prepare();
            ready_tx.send(()).ok();
            reg.await;
            // Drop reg without doing anything — permit consumed, no allocation
        });

        // Wait for task A to register
        ready_rx.await.ok();

        // Task B: registers after A
        let (b_ready_tx, b_ready_rx) = tokio::sync::oneshot::channel::<()>();
        let w2 = Arc::clone(&waiters);
        let h_b = tokio::spawn(async move {
            let reg = Waiter::register(&*w2);
            tokio::pin!(reg);
            reg.as_mut().prepare();
            b_ready_tx.send(()).ok();
            reg.await;
        });

        // Wait for task B to register and prepare
        b_ready_rx.await.ok();

        // One wake — task A gets the permit (first in Notify queue)
        Waiter::wake(&*waiters);

        // Let task A run to completion (consumes permit, drops registration)
        let _ = h_a.await;

        // Task B must complete — propagation from A's drop must re-notify
        timeout(Duration::from_secs(2), h_b)
            .await
            .expect("task B must not stall when A drops after wake")
            .expect("task B should not panic");
    }

    /// When the woken waiter is the last waiter (count == 0), dropping it
    /// must NOT store a stale permit. A stale permit would cause the next
    /// registrant to immediately wake, fail allocation, drop, re-notify —
    /// creating a hot retry loop.
    #[tokio::test(flavor = "current_thread")]
    async fn fixed_last_waiter_woken_drop_no_stale_permit() {
        let waiters = Arc::new(NotifyWaiters::new(1));

        // Single waiter — no peers
        let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<()>();
        let w = Arc::clone(&waiters);
        let h = tokio::spawn(async move {
            let reg = Waiter::register(&*w);
            tokio::pin!(reg);
            reg.as_mut().prepare();
            ready_tx.send(()).ok();
            reg.await;
        });

        ready_rx.await.ok();

        // Wake the sole waiter
        Waiter::wake(&*waiters);
        let _ = h.await;

        // No waiters remain. If a stale permit was stored, the next
        // registration would resolve immediately (spurious wake).
        let (ready_tx2, ready_rx2) = tokio::sync::oneshot::channel::<()>();
        let w2 = Arc::clone(&waiters);
        let h2 = tokio::spawn(async move {
            let reg = Waiter::register(&*w2);
            tokio::pin!(reg);
            reg.as_mut().prepare();
            ready_tx2.send(()).ok();
            // This must NOT resolve immediately — no real wake happened
            reg.await;
        });

        ready_rx2.await.ok();

        // h2 should still be pending (no stale permit)
        assert!(!h2.is_finished(), "stale permit caused spurious wake");

        // Clean up: wake h2 so it completes
        Waiter::wake(&*waiters);
        timeout(Duration::from_secs(1), h2)
            .await
            .expect("cleanup wake should work")
            .expect("no panic");
    }

    #[tokio::test]
    async fn fixed_custom_waiter_supported() {
        let waiters = CountingWaiters::new(1);
        let arena = Arc::new(
            FixedArena::with_slot_capacity(
                NonZeroUsize::new(1).unwrap(),
                NonZeroUsize::new(32).unwrap(),
            )
            .build_async_with(waiters.clone())
            .unwrap(),
        );
        let buf = arena.allocate().unwrap();

        let baseline = waiters.registrations();
        let arena2 = Arc::clone(&arena);
        let handle = tokio::spawn(async move { arena2.allocate_async().await.capacity() });
        waiters.wait_for_registrations(baseline + 1).await;
        drop(buf);

        let cap = timeout(Duration::from_secs(2), handle)
            .await
            .expect("should not timeout")
            .expect("task should not panic");
        assert_eq!(cap, 32);
        assert!(waiters.registrations() > baseline);
        assert!(waiters.wakes() >= 1);
    }

    // -- Buddy arena tests --

    #[tokio::test]
    async fn buddy_allocate_async_waits_then_succeeds() {
        let waiters = CountingWaiters::new(4);
        let arena = Arc::new(
            BuddyArena::builder(
                BuddyGeometry::exact(
                    NonZeroUsize::new(4096).unwrap(),
                    NonZeroUsize::new(512).unwrap(),
                )
                .unwrap(),
            )
            .build_async_with(waiters.clone())
            .unwrap(),
        );
        // The held block covers the arena. A free block lets the first attempt
        // succeed with no registration, and the wait below then never ends.
        let buf = arena.allocate(NonZeroUsize::new(4096).unwrap()).unwrap();

        let baseline = waiters.registrations();
        let arena2 = Arc::clone(&arena);
        let handle = tokio::spawn(async move {
            let buf = arena2
                .allocate_async(NonZeroUsize::new(2048).unwrap())
                .await
                .unwrap();
            buf.capacity()
        });

        waiters.wait_for_registrations(baseline + 1).await;
        drop(buf);

        let cap = timeout(Duration::from_secs(2), handle)
            .await
            .expect("should not timeout")
            .expect("task should not panic");
        assert_eq!(cap, 2048);
    }

    #[tokio::test]
    async fn buddy_allocate_async_oversized_fails_fast() {
        let arena = BuddyArena::builder(
            BuddyGeometry::exact(
                NonZeroUsize::new(4096).unwrap(),
                NonZeroUsize::new(512).unwrap(),
            )
            .unwrap(),
        )
        .build_async()
        .unwrap();

        // A request larger than the whole arena can never be satisfied by any
        // free or coalesce, so it must return immediately rather than park.
        let err = timeout(
            Duration::from_secs(1),
            arena.allocate_async(NonZeroUsize::new(8192).unwrap()),
        )
        .await
        .expect("oversized request must not hang")
        .unwrap_err();
        assert_eq!(err, crate::AllocError::RequestTooLarge);
    }

    #[tokio::test]
    async fn buddy_multiple_waiters_all_served() {
        let waiters = CountingWaiters::new(4);
        let arena = Arc::new(
            BuddyArena::builder(
                BuddyGeometry::exact(
                    NonZeroUsize::new(4096).unwrap(),
                    NonZeroUsize::new(512).unwrap(),
                )
                .unwrap(),
            )
            .build_async_with(waiters.clone())
            .unwrap(),
        );
        let buf1 = arena.allocate(NonZeroUsize::new(2048).unwrap()).unwrap();
        let buf2 = arena.allocate(NonZeroUsize::new(2048).unwrap()).unwrap();

        let baseline = waiters.registrations();
        let a1 = Arc::clone(&arena);
        let h1 = tokio::spawn(async move {
            a1.allocate_async(NonZeroUsize::new(2048).unwrap())
                .await
                .unwrap()
                .capacity()
        });
        let a2 = Arc::clone(&arena);
        let h2 = tokio::spawn(async move {
            a2.allocate_async(NonZeroUsize::new(2048).unwrap())
                .await
                .unwrap()
                .capacity()
        });

        waiters.wait_for_registrations(baseline + 2).await;
        drop(buf1);
        drop(buf2);

        let (r1, r2) = tokio::join!(
            timeout(Duration::from_secs(2), h1),
            timeout(Duration::from_secs(2), h2),
        );
        assert_eq!(r1.unwrap().unwrap(), 2048);
        assert_eq!(r2.unwrap().unwrap(), 2048);
    }

    /// Per-order wake prevents the starvation scenario where a large waiter
    /// is starved because a small waiter steals the coalesced block.
    #[tokio::test]
    async fn buddy_large_waiter_not_starved_by_small() {
        let waiters = CountingWaiters::new(4);
        let arena = Arc::new(
            BuddyArena::builder(
                BuddyGeometry::exact(
                    NonZeroUsize::new(4096).unwrap(),
                    NonZeroUsize::new(512).unwrap(),
                )
                .unwrap(),
            )
            .build_async_with(waiters.clone())
            .unwrap(),
        );
        let buf1 = arena.allocate(NonZeroUsize::new(2048).unwrap()).unwrap();
        let buf2 = arena.allocate(NonZeroUsize::new(2048).unwrap()).unwrap();

        let (small_tx, small_rx) = tokio::sync::oneshot::channel::<()>();
        let (small_ready_tx, small_ready_rx) = tokio::sync::oneshot::channel::<()>();

        let baseline = waiters.registrations();
        let arena_large = Arc::clone(&arena);
        let large = tokio::spawn(async move {
            arena_large
                .allocate_async(NonZeroUsize::new(4096).unwrap())
                .await
                .unwrap()
                .capacity()
        });
        waiters.wait_for_registrations(baseline + 1).await;

        let arena_small = Arc::clone(&arena);
        let small = tokio::spawn(async move {
            let buf = arena_small
                .allocate_async(NonZeroUsize::new(512).unwrap())
                .await
                .unwrap();
            let cap = buf.capacity();
            small_ready_tx.send(()).ok();
            small_rx.await.ok();
            drop(buf);
            cap
        });
        waiters.wait_for_registrations(baseline + 2).await;

        drop(buf1);
        // Small waiter is woken (freed order 2 satisfies order 0) and allocates.
        small_ready_rx.await.ok();

        drop(buf2);

        small_tx.send(()).ok();

        let large_cap = timeout(Duration::from_secs(2), large)
            .await
            .expect("large waiter should not starve")
            .expect("task should not panic");
        assert_eq!(large_cap, 4096);

        let small_cap = timeout(Duration::from_secs(2), small)
            .await
            .expect("small waiter should complete")
            .expect("task should not panic");
        assert_eq!(small_cap, 512);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn buddy_large_request_unblocks_after_coalesce() {
        let waiters = CountingWaiters::new(4);
        let arena = Arc::new(
            BuddyArena::builder(
                BuddyGeometry::exact(
                    NonZeroUsize::new(4096).unwrap(),
                    NonZeroUsize::new(512).unwrap(),
                )
                .unwrap(),
            )
            .build_async_with(waiters.clone())
            .unwrap(),
        );
        let buf1 = arena.allocate(NonZeroUsize::new(2048).unwrap()).unwrap();
        let buf2 = arena.allocate(NonZeroUsize::new(2048).unwrap()).unwrap();

        let baseline = waiters.registrations();
        let arena2 = Arc::clone(&arena);
        let handle = tokio::spawn(async move {
            let buf = arena2
                .allocate_async(NonZeroUsize::new(4096).unwrap())
                .await
                .unwrap();
            buf.capacity()
        });

        waiters.wait_for_registrations(baseline + 1).await;
        drop(buf1);
        // Freed order 2 only wakes orders 0..=2; the order-3 waiter is not
        // woken, so it remains registered and the handle stays pending.
        tokio::task::yield_now().await;
        assert!(!handle.is_finished());
        drop(buf2);

        let cap = timeout(Duration::from_secs(2), handle)
            .await
            .expect("should not timeout")
            .expect("task should not panic");
        assert_eq!(cap, 4096);
    }

    #[tokio::test]
    async fn buddy_cancellation_does_not_leak() {
        let waiters = CountingWaiters::new(4);
        let arena = Arc::new(
            BuddyArena::builder(
                BuddyGeometry::exact(
                    NonZeroUsize::new(4096).unwrap(),
                    NonZeroUsize::new(512).unwrap(),
                )
                .unwrap(),
            )
            .build_async_with(waiters.clone())
            .unwrap(),
        );
        let buf = arena.allocate(NonZeroUsize::new(4096).unwrap()).unwrap();

        let baseline = waiters.registrations();
        let arena2 = Arc::clone(&arena);
        let handle =
            tokio::spawn(
                async move { arena2.allocate_async(NonZeroUsize::new(512).unwrap()).await },
            );
        waiters.wait_for_registrations(baseline + 1).await;
        handle.abort();
        let _ = handle.await;

        drop(buf);
        let _buf2 = arena.allocate(NonZeroUsize::new(4096).unwrap()).unwrap();
    }

    #[tokio::test]
    async fn buddy_custom_waiter_supported() {
        let waiters = CountingWaiters::new(4);
        let arena = Arc::new(
            BuddyArena::builder(
                BuddyGeometry::exact(
                    NonZeroUsize::new(4096).unwrap(),
                    NonZeroUsize::new(512).unwrap(),
                )
                .unwrap(),
            )
            .build_async_with(waiters.clone())
            .unwrap(),
        );
        // The held block covers the arena, so the request must call `register`.
        let buf = arena.allocate(NonZeroUsize::new(4096).unwrap()).unwrap();

        let baseline = waiters.registrations();
        let arena2 = Arc::clone(&arena);
        let handle = tokio::spawn(async move {
            arena2
                .allocate_async(NonZeroUsize::new(2048).unwrap())
                .await
                .unwrap()
                .capacity()
        });
        waiters.wait_for_registrations(baseline + 1).await;
        drop(buf);

        let cap = timeout(Duration::from_secs(2), handle)
            .await
            .expect("should not timeout")
            .expect("task should not panic");
        assert_eq!(cap, 2048);
        assert!(waiters.registrations() > baseline);
        assert!(waiters.wakes() >= 1);
    }

    /// Multiple waiters at different orders are all served from one freed block
    /// via buddy splitting.
    #[tokio::test]
    async fn buddy_multi_order_waiters_served_via_split() {
        let waiters = CountingWaiters::new(4);
        let arena = Arc::new(
            BuddyArena::builder(
                BuddyGeometry::exact(
                    NonZeroUsize::new(4096).unwrap(),
                    NonZeroUsize::new(512).unwrap(),
                )
                .unwrap(),
            )
            .build_async_with(waiters.clone())
            .unwrap(),
        );
        let buf = arena.allocate(NonZeroUsize::new(4096).unwrap()).unwrap();

        let baseline = waiters.registrations();
        let a1 = Arc::clone(&arena);
        let h1 = tokio::spawn(async move {
            a1.allocate_async(NonZeroUsize::new(2048).unwrap())
                .await
                .unwrap()
                .capacity()
        });

        let a2 = Arc::clone(&arena);
        let h2 = tokio::spawn(async move {
            a2.allocate_async(NonZeroUsize::new(512).unwrap())
                .await
                .unwrap()
                .capacity()
        });

        waiters.wait_for_registrations(baseline + 2).await;

        drop(buf);

        let (r1, r2) = tokio::join!(
            timeout(Duration::from_secs(2), h1),
            timeout(Duration::from_secs(2), h2),
        );
        assert_eq!(r1.unwrap().unwrap(), 2048);
        assert_eq!(r2.unwrap().unwrap(), 512);
    }

    // -- Race-heavy cancellation/wake interleaving tests --

    /// Many concurrent cancellations interleaved with wakes must not corrupt
    /// the count invariant or double-take tx.
    #[tokio::test]
    async fn buddy_cancel_wake_interleaving_count_invariant() {
        let waiters = CountingWaiters::new(5);
        let arena = Arc::new(
            BuddyArena::builder(
                BuddyGeometry::exact(
                    NonZeroUsize::new(8192).unwrap(),
                    NonZeroUsize::new(512).unwrap(),
                )
                .unwrap(),
            )
            .build_async_with(waiters.clone())
            .unwrap(),
        );

        for _ in 0..20 {
            // Allocate individual blocks so each free wakes one waiter
            let mut bufs = Vec::new();
            while let Ok(buf) = arena.allocate(NonZeroUsize::new(512).unwrap()) {
                bufs.push(buf);
            }

            let waiter_count = 4;
            let cancel_count = 2;
            let baseline = waiters.registrations();
            let mut handles = Vec::new();
            for _ in 0..waiter_count {
                let a = Arc::clone(&arena);
                handles.push(tokio::spawn(async move {
                    a.allocate_async(NonZeroUsize::new(512).unwrap())
                        .await
                        .unwrap()
                }));
            }
            waiters
                .wait_for_registrations(baseline + waiter_count)
                .await;

            // Cancel some waiters (h.await ensures abort completes)
            for h in handles.drain(..cancel_count) {
                h.abort();
                let _ = h.await;
            }

            // Free enough blocks for remaining waiters
            let remaining = waiter_count - cancel_count;
            for buf in bufs.drain(..remaining) {
                drop(buf);
            }

            for h in handles {
                let buf = timeout(Duration::from_secs(2), h)
                    .await
                    .expect("waiter should complete")
                    .expect("task should not panic");
                drop(buf);
            }

            // Free remaining blocks
            drop(bufs);
        }
    }

    /// Teardown while waiters are live must not panic or leak.
    #[tokio::test]
    async fn buddy_teardown_with_live_waiters() {
        let waiters = CountingWaiters::new(4);
        for _ in 0..20 {
            let arena = Arc::new(
                BuddyArena::builder(
                    BuddyGeometry::exact(
                        NonZeroUsize::new(4096).unwrap(),
                        NonZeroUsize::new(512).unwrap(),
                    )
                    .unwrap(),
                )
                .build_async_with(waiters.clone())
                .unwrap(),
            );
            let _buf = arena.allocate(NonZeroUsize::new(4096).unwrap()).unwrap();

            let baseline = waiters.registrations();
            let mut handles = Vec::new();
            for _ in 0..4 {
                let a = Arc::clone(&arena);
                handles.push(tokio::spawn(async move {
                    a.allocate_async(NonZeroUsize::new(512).unwrap())
                        .await
                        .unwrap()
                }));
            }
            waiters.wait_for_registrations(baseline + 4).await;

            // Drop arena while waiters are still registered — they hold Arc clones
            // so no UB, but the waiters will never complete
            drop(arena);
            drop(_buf);

            // Abort all waiters — this exercises the Drop path with Live state
            for h in handles {
                h.abort();
                let _ = h.await;
            }
        }
    }

    #[cfg(not(loom))]
    fn revoked_entry() -> Arc<WaiterEntry> {
        let tombstone = Arc::new(WaiterEntry::new(oneshot::channel::<usize>().0, 0));
        tombstone.state.store(REVOKED, AtomicOrdering::Relaxed);
        tombstone
    }

    /// A wake must go past the revoked entries in front of a live waiter. If
    /// a run of cancellations stops the wake before the live waiter, the
    /// block stays free.
    #[cfg(not(loom))]
    #[test]
    fn buddy_wake_reaches_live_waiter_behind_tombstones() {
        for tombstones in [7, 8, 9, 64, 1000] {
            let waiters = NotifyWaiters::new(1);
            let slot = &waiters.inner.buddy_orders[0];
            let (live_tx, mut live_rx) = oneshot::channel::<usize>();
            let live = Arc::new(WaiterEntry::new(live_tx, 1));
            {
                let mut queue = slot.queue.lock().unwrap();
                for _ in 0..tombstones {
                    queue.push_back(revoked_entry());
                }
                queue.push_back(Arc::clone(&live));
                slot.count.store(1, Ordering::Release);
                slot.head_timestamp.store(1, AtomicOrdering::Release);
            }

            waiters.inner.buddy_wake(0);

            assert_eq!(
                live_rx.try_recv().ok(),
                Some(0),
                "live waiter behind {tombstones} tombstones was not woken"
            );
            assert_eq!(live.state.load(AtomicOrdering::Relaxed), WOKEN);
            assert_eq!(slot.count.load(Ordering::Acquire), 0);
            assert!(slot.queue.lock().unwrap().is_empty());
            assert_eq!(
                slot.head_timestamp.load(AtomicOrdering::Acquire),
                NO_WAITERS_TIMESTAMP
            );
        }
    }

    /// One wake call delivers one wake to each candidate order, and one only.
    /// The test puts a tombstone run and two live waiters at each of 10
    /// orders. The first waiter of each order gets the wake. The second stays
    /// queued.
    #[cfg(not(loom))]
    #[test]
    fn buddy_wake_delivers_one_wake_to_each_candidate_order() {
        let orders = 10;
        let waiters = NotifyWaiters::new(orders);
        let mut live = Vec::new();
        for order in 0..orders {
            let slot = &waiters.inner.buddy_orders[order];
            let mut queue = slot.queue.lock().unwrap();
            for _ in 0..8 {
                queue.push_back(revoked_entry());
            }
            let pair: [_; 2] = core::array::from_fn(|_| {
                let (tx, rx) = oneshot::channel::<usize>();
                let entry = Arc::new(WaiterEntry::new(tx, order as u64));
                queue.push_back(Arc::clone(&entry));
                (entry, rx)
            });
            slot.count.store(2, Ordering::Release);
            slot.head_timestamp
                .store(order as u64, AtomicOrdering::Release);
            live.push(pair);
        }

        waiters.inner.buddy_wake(orders - 1);

        for (order, [(first, first_rx), (second, second_rx)]) in live.iter_mut().enumerate() {
            let slot = &waiters.inner.buddy_orders[order];
            assert_eq!(
                first_rx.try_recv().ok(),
                Some(orders - 1),
                "order {order} got no wake"
            );
            assert_eq!(first.state.load(AtomicOrdering::Relaxed), WOKEN);
            assert!(second_rx.try_recv().is_err(), "order {order} got two wakes");
            assert_eq!(second.state.load(AtomicOrdering::Relaxed), LIVE);
            assert_eq!(slot.count.load(Ordering::Acquire), 1);
            let queue = slot.queue.lock().unwrap();
            assert_eq!(queue.len(), 1);
            assert!(Arc::ptr_eq(&queue[0], second));
        }
    }

    /// A split calls `wake` only while an allocation call waits. Then it
    /// calls `wake` one time for each block that it makes available.
    #[cfg(not(loom))]
    #[test]
    fn buddy_split_calls_wake_only_while_a_call_waits() {
        #[derive(Clone)]
        struct RecordingWaiters {
            inner: NotifyWaiters,
            orders: Arc<std::sync::Mutex<Vec<usize>>>,
        }

        impl BuddyWaiter for RecordingWaiters {
            type Registration = BuddyRegistration;

            fn register(&self, order: usize) -> BuddyRegistration {
                BuddyWaiter::register(&self.inner, order)
            }

            fn wake(&self, freed_order: usize) {
                self.orders.lock().unwrap().push(freed_order);
                BuddyWaiter::wake(&self.inner, freed_order);
            }
        }

        let waiters = RecordingWaiters {
            inner: NotifyWaiters::new(4),
            orders: Arc::default(),
        };
        let size = |units: usize| NonZeroUsize::new(512 * units).unwrap();
        let arena = BuddyArena::builder(BuddyGeometry::exact(size(8), size(1)).unwrap())
            .build_async_with(waiters.clone())
            .unwrap();
        let calls = || core::mem::take(&mut *waiters.orders.lock().unwrap());
        let mut cx = Context::from_waker(Waker::noop());

        let held = arena.allocate(size(1)).unwrap();
        assert!(
            calls().is_empty(),
            "a split called wake while no call waited"
        );

        let mut full = Box::pin(arena.allocate_async(size(8)));
        assert!(full.as_mut().poll(&mut cx).is_pending());
        let unit = arena.allocate(size(1)).unwrap();
        assert!(
            calls().is_empty(),
            "an allocation with no split called wake"
        );
        let pair_unit = arena.allocate(size(1)).unwrap();
        assert_eq!(calls(), [0]);
        let next_unit = arena.allocate(size(1)).unwrap();
        assert!(
            calls().is_empty(),
            "an allocation with no split called wake"
        );
        let quad_unit = arena.allocate(size(1)).unwrap();
        assert_eq!(calls(), [0, 1]);

        drop((held, unit, pair_unit, next_unit, quad_unit));
        assert_eq!(calls(), [0, 1, 0, 2, 3]);
        let Poll::Ready(Ok(buffer)) = full.as_mut().poll(&mut cx) else {
            panic!("the call did not complete after the free of the full arena");
        };
        drop(buffer);
        assert_eq!(calls(), [3]);
        let held = arena.allocate(size(1)).unwrap();
        assert!(
            calls().is_empty(),
            "a split called wake after the call completed"
        );

        let mut dropped = Box::pin(arena.allocate_async(size(8)));
        assert!(dropped.as_mut().poll(&mut cx).is_pending());
        drop(dropped);
        let unit = arena.allocate(size(1)).unwrap();
        let pair_unit = arena.allocate(size(1)).unwrap();
        assert!(
            calls().is_empty(),
            "a split called wake after the caller dropped the call"
        );
        drop((held, unit, pair_unit));
    }

    #[cfg(not(loom))]
    #[test]
    fn buddy_wake_failed_send_reaches_same_order_successor() {
        struct CheckUnlocked {
            waiters: Arc<NotifyWaitersInner>,
            wakes: AtomicUsize,
        }

        impl std::task::Wake for CheckUnlocked {
            fn wake(self: Arc<Self>) {
                assert!(
                    self.waiters.buddy_orders[0].queue.try_lock().is_ok(),
                    "delivery invoked a waker while holding the queue lock"
                );
                self.wakes.fetch_add(1, AtomicOrdering::Relaxed);
            }
        }

        let waiters = NotifyWaiters::new(2);
        let slot = &waiters.inner.buddy_orders[0];
        let mut failed = waiters.buddy_register(0);
        let mut revoked = waiters.buddy_register(0);
        let mut successor = waiters.buddy_register(0);
        let mut remaining = waiters.buddy_register(0);
        for reg in [&mut failed, &mut revoked, &mut successor, &mut remaining] {
            Pin::new(reg).prepare();
        }
        Pin::new(&mut revoked).revoke();
        let probe = Arc::new(CheckUnlocked {
            waiters: Arc::clone(&waiters.inner),
            wakes: AtomicUsize::new(0),
        });
        let waker = std::task::Waker::from(Arc::clone(&probe));
        let mut cx = Context::from_waker(&waker);
        assert!(Pin::new(&mut successor).poll(&mut cx).is_pending());

        // Keep the entry live so the wake wins the CAS but cannot deliver.
        drop(failed.rx.take());
        waiters.inner.buddy_wake(1);

        assert_eq!(
            failed
                .entry
                .as_ref()
                .unwrap()
                .state
                .load(AtomicOrdering::Relaxed),
            WOKEN
        );
        assert_eq!(
            successor.rx.as_mut().unwrap().try_recv().ok(),
            Some(1),
            "failed delivery must offer the freed order to the same-order successor"
        );
        assert_eq!(probe.wakes.load(AtomicOrdering::Relaxed), 1);
        assert_eq!(slot.count.load(Ordering::Acquire), 1);
        assert_eq!(slot.queue.lock().unwrap().len(), 1);
        assert_eq!(
            slot.head_timestamp.load(AtomicOrdering::Acquire),
            remaining.entry.as_ref().unwrap().timestamp
        );
        assert_eq!(waiters.inner.streak_state.load(AtomicOrdering::Relaxed), 1);
        assert_eq!(
            remaining.rx.as_mut().unwrap().try_recv(),
            Err(oneshot::error::TryRecvError::Empty)
        );

        drop(failed);
        drop(revoked);
        drop(successor);
        assert_eq!(slot.count.load(Ordering::Acquire), 1);
        assert_eq!(
            remaining
                .entry
                .as_ref()
                .unwrap()
                .state
                .load(AtomicOrdering::Relaxed),
            LIVE
        );
        drop(remaining);
        assert_eq!(slot.count.load(Ordering::Acquire), 0);
    }

    /// A failed send is a cancellation that occurs after the wake wins the CAS.
    /// Like a revoked entry, it is not the delivery of its order. If it is, a
    /// failed send hides the same-order survivor from this free.
    #[cfg(not(loom))]
    #[test]
    fn buddy_wake_failed_sends_do_not_hide_survivor() {
        for earlier_delivery in [false, true] {
            let waiters = NotifyWaiters::new(2);
            let mut earlier = waiters.buddy_register(0);
            if earlier_delivery {
                Pin::new(&mut earlier).prepare();
                waiters.inner.buddy_orders[0]
                    .head_timestamp
                    .store(0, AtomicOrdering::Release);
            }
            waiters.inner.streak_state.store(3, AtomicOrdering::Relaxed);

            let slot = &waiters.inner.buddy_orders[1];
            let mut failed = Vec::new();
            let (tx, mut survivor_rx) = oneshot::channel();
            const FAILED_SENDS: usize = 8;
            let timestamp = ORDER_BONUS_NS * 4 + DEPTH_BONUS_NS * FAILED_SENDS as u64;
            let survivor = Arc::new(WaiterEntry::new(tx, timestamp + FAILED_SENDS as u64));
            {
                let mut queue = slot.queue.lock().unwrap();
                for i in 0..FAILED_SENDS {
                    let (tx, rx) = oneshot::channel();
                    drop(rx);
                    let entry = Arc::new(WaiterEntry::new(tx, timestamp + i as u64));
                    queue.push_back(Arc::clone(&entry));
                    failed.push(entry);
                }
                queue.push_back(Arc::clone(&survivor));
                slot.count.store(FAILED_SENDS + 1, Ordering::Release);
                slot.head_timestamp
                    .store(timestamp, AtomicOrdering::Release);
            }
            let expected_orders: &[usize] = if earlier_delivery { &[0, 1] } else { &[1] };
            assert_eq!(waiters.inner.score_orders(1).as_slice(), expected_orders);

            waiters.inner.buddy_wake(1);

            for entry in &failed {
                assert_eq!(entry.state.load(AtomicOrdering::Relaxed), WOKEN);
            }
            assert_eq!(
                survivor_rx.try_recv().ok(),
                Some(1),
                "failed sends hid the survivor from this free"
            );
            assert_eq!(survivor.state.load(AtomicOrdering::Relaxed), WOKEN);
            if earlier_delivery {
                assert_eq!(earlier.rx.as_mut().unwrap().try_recv().ok(), Some(1));
            }
            assert_eq!(
                waiters.inner.buddy_orders[0].count.load(Ordering::Acquire),
                0
            );
            assert_eq!(slot.count.load(Ordering::Acquire), 0);
            assert!(slot.queue.lock().unwrap().is_empty());
            assert_eq!(
                slot.head_timestamp.load(AtomicOrdering::Acquire),
                NO_WAITERS_TIMESTAMP
            );
            assert_eq!(
                waiters.inner.streak_state.load(AtomicOrdering::Relaxed),
                (1u64 << 32) | 1
            );
        }
    }

    #[cfg(not(loom))]
    #[test]
    fn buddy_wake_failed_send_without_successor_preserves_streak() {
        let waiters = NotifyWaiters::new(2);
        let slot = &waiters.inner.buddy_orders[1];
        let mut failed = waiters.buddy_register(1);
        Pin::new(&mut failed).prepare();
        drop(failed.rx.take());
        waiters.inner.streak_state.store(3, AtomicOrdering::Relaxed);

        waiters.inner.buddy_wake(1);

        assert_eq!(
            failed
                .entry
                .as_ref()
                .unwrap()
                .state
                .load(AtomicOrdering::Relaxed),
            WOKEN
        );
        assert_eq!(slot.count.load(Ordering::Acquire), 0);
        assert!(slot.queue.lock().unwrap().is_empty());
        assert_eq!(
            slot.head_timestamp.load(AtomicOrdering::Acquire),
            NO_WAITERS_TIMESTAMP
        );
        assert_eq!(waiters.inner.streak_state.load(AtomicOrdering::Relaxed), 3);
        drop(failed);
        assert_eq!(slot.count.load(Ordering::Acquire), 0);
    }

    #[cfg(not(loom))]
    fn streak(order: u64, count: u32) -> u64 {
        (order << 32) | u64::from(count)
    }

    #[cfg(not(loom))]
    #[test]
    fn score_orders_puts_order_with_streak_last() {
        let waiters = NotifyWaiters::new(3);
        let mut registrations = Vec::new();
        for order in 0..3 {
            let mut registration = waiters.buddy_register(order);
            Pin::new(&mut registration).prepare();
            // These timestamps make the scores go up with the order.
            waiters.inner.buddy_orders[order]
                .head_timestamp
                .store((order as u64 + 1) * 1_000_000, AtomicOrdering::Release);
            registrations.push(registration);
        }
        let set = |state| {
            waiters
                .inner
                .streak_state
                .store(state, AtomicOrdering::Relaxed)
        };

        set(streak(0, MAX_CONSECUTIVE - 1));
        assert_eq!(waiters.inner.score_orders(2), [0, 1, 2]);
        set(streak(0, MAX_CONSECUTIVE));
        assert_eq!(waiters.inner.score_orders(2), [1, 2, 0]);
        set(streak(1, MAX_CONSECUTIVE));
        assert_eq!(waiters.inner.score_orders(2), [0, 2, 1]);
        set(streak(2, MAX_CONSECUTIVE));
        assert_eq!(waiters.inner.score_orders(1), [0, 1]);
    }

    /// The delivery to the other candidate order fails, and that order has
    /// no other waiter. The order with the streak must get the wake.
    #[cfg(not(loom))]
    #[test]
    fn buddy_wake_reaches_order_with_streak_after_failed_send() {
        let waiters = NotifyWaiters::new(2);
        let mut with_streak = waiters.buddy_register(0);
        Pin::new(&mut with_streak).prepare();
        waiters
            .inner
            .streak_state
            .store(streak(0, MAX_CONSECUTIVE), AtomicOrdering::Relaxed);
        let mut failed = waiters.buddy_register(1);
        Pin::new(&mut failed).prepare();
        drop(failed.rx.take());

        waiters.inner.buddy_wake(1);

        assert_eq!(with_streak.rx.as_mut().unwrap().try_recv(), Ok(1));
    }

    // -- Wake propagation regression tests --

    /// A registration dropped while holding an undelivered wake (cancelled
    /// after the oneshot fired but before it was polled) must propagate the
    /// freed order to the next waiter instead of swallowing it.
    #[cfg(not(loom))]
    #[test]
    fn buddy_unpolled_wake_drop_propagates_to_next_waiter() {
        let waiters = NotifyWaiters::new(1);

        let mut reg1 = waiters.buddy_register(0);
        let mut reg2 = waiters.buddy_register(0);
        let entry1 = Arc::clone(reg1.entry.as_ref().unwrap());
        let entry2 = Arc::clone(reg2.entry.as_ref().unwrap());
        Pin::new(&mut reg1).prepare();
        Pin::new(&mut reg2).prepare();

        waiters.inner.buddy_wake(0);
        assert_eq!(entry1.state.load(AtomicOrdering::Relaxed), WOKEN);
        assert_eq!(entry2.state.load(AtomicOrdering::Relaxed), LIVE);

        drop(reg1);

        assert_eq!(
            entry2.state.load(AtomicOrdering::Relaxed),
            WOKEN,
            "unconsumed wake lost on drop"
        );
    }

    /// A registration dropped after observing its wake (polled Ready) must
    /// NOT re-broadcast it. In the allocation loop this drop point is only
    /// reachable after a failed retry, and the failed retry proves the block
    /// is gone; re-broadcasting from re-registering waiters turns one free
    /// into a perpetual wake storm among parked waiters under saturation.
    #[cfg(not(loom))]
    #[test]
    fn buddy_polled_wake_drop_does_not_rebroadcast() {
        let waiters = NotifyWaiters::new(1);

        let mut reg1 = waiters.buddy_register(0);
        let mut reg2 = waiters.buddy_register(0);
        let entry2 = Arc::clone(reg2.entry.as_ref().unwrap());
        Pin::new(&mut reg1).prepare();
        Pin::new(&mut reg2).prepare();

        waiters.inner.buddy_wake(0);
        let waker = std::task::Waker::noop();
        let mut cx = Context::from_waker(waker);
        assert!(Pin::new(&mut reg1).poll(&mut cx).is_ready());

        drop(reg1);

        assert_eq!(
            entry2.state.load(AtomicOrdering::Relaxed),
            LIVE,
            "observed wake re-broadcast: propagation does not converge"
        );
    }

    /// A wake that lands unpolled after revoke (the waiter allocated without
    /// ever observing the delivery) is recovered from the receiver at drop
    /// and re-routed to the next waiter.
    #[cfg(not(loom))]
    #[test]
    fn buddy_drop_recovers_wake_unobserved_by_revoke() {
        let waiters = NotifyWaiters::new(1);

        let mut reg1 = waiters.buddy_register(0);
        let mut reg2 = waiters.buddy_register(0);
        let entry2 = Arc::clone(reg2.entry.as_ref().unwrap());
        Pin::new(&mut reg1).prepare();
        Pin::new(&mut reg2).prepare();

        // Wake delivered but never polled; the fast path then succeeds and
        // revokes without ever observing the delivery.
        waiters.inner.buddy_wake(0);
        Pin::new(&mut reg1).revoke();

        drop(reg1);

        assert_eq!(
            entry2.state.load(AtomicOrdering::Relaxed),
            WOKEN,
            "wake delivered after revoke was lost instead of re-routed"
        );
        assert_eq!(reg2.rx.as_mut().unwrap().try_recv().ok(), Some(0));
    }

    /// An unobserved wake tunnels through a chain of cancelled waiters until
    /// it reaches a live one. The chain consumes one queue entry per hop and
    /// cancelled waiters do not re-register, so it always terminates.
    #[cfg(not(loom))]
    #[test]
    fn buddy_cancelled_chain_propagates_transitively() {
        let waiters = NotifyWaiters::new(1);

        let mut reg1 = waiters.buddy_register(0);
        let mut reg2 = waiters.buddy_register(0);
        let mut reg3 = waiters.buddy_register(0);
        let entry2 = Arc::clone(reg2.entry.as_ref().unwrap());
        let entry3 = Arc::clone(reg3.entry.as_ref().unwrap());
        Pin::new(&mut reg1).prepare();
        Pin::new(&mut reg2).prepare();
        Pin::new(&mut reg3).prepare();

        // Delivered to reg1, which dies without polling: reg2 inherits.
        waiters.inner.buddy_wake(0);
        drop(reg1);
        assert_eq!(entry2.state.load(AtomicOrdering::Relaxed), WOKEN);

        // reg2 also dies without polling: the wake must reach reg3.
        drop(reg2);
        assert_eq!(
            entry3.state.load(AtomicOrdering::Relaxed),
            WOKEN,
            "wake lost inside a cancelled-waiter chain"
        );
    }

    /// The count for a wait loop that runs with no arena.
    fn no_waiting() -> crate::sync::atomic::AtomicUsize {
        crate::sync::atomic::AtomicUsize::new(0)
    }

    /// End-to-end storm regression: one free against always-failing waiters
    /// must produce a bounded number of retries, not a self-sustaining wake
    /// loop among re-registering waiters.
    #[tokio::test(flavor = "current_thread")]
    async fn buddy_single_free_causes_bounded_retries() {
        let waiters = Arc::new(NotifyWaiters::new(1));
        let retries = Arc::new(AtomicUsize::new(0));

        for _ in 0..2 {
            let w = Arc::clone(&waiters);
            let r = Arc::clone(&retries);
            tokio::spawn(async move {
                allocate_with_buddy_waiter(w.as_ref(), &no_waiting(), 0, move || {
                    r.fetch_add(1, AtomicOrdering::Relaxed);
                    None::<()>
                })
                .await
            });
        }
        while waiters.inner.buddy_orders[0].count.load(Ordering::Acquire) < 2 {
            tokio::task::yield_now().await;
        }
        let baseline = retries.load(AtomicOrdering::Relaxed);

        waiters.inner.buddy_wake(0);
        for _ in 0..500 {
            tokio::task::yield_now().await;
        }

        let after_wake = retries.load(AtomicOrdering::Relaxed) - baseline;
        assert!(
            after_wake <= 4,
            "wake storm: {after_wake} retries from a single free"
        );
    }

    /// End-to-end through the allocation loop: a waiter cancelled after its
    /// wake was delivered but before its task ran hands the wake to the next
    /// waiter instead of stalling it until an unrelated free.
    #[tokio::test(flavor = "current_thread")]
    async fn buddy_cancelled_after_delivery_hands_wake_to_next_waiter() {
        let waiters = Arc::new(NotifyWaiters::new(1));
        let available = Arc::new(AtomicUsize::new(0));

        // Waiter A parks first (front of the queue).
        let wa = Arc::clone(&waiters);
        let a = tokio::spawn(async move {
            allocate_with_buddy_waiter(wa.as_ref(), &no_waiting(), 0, || None::<()>).await
        });
        while waiters.inner.buddy_orders[0].count.load(Ordering::Acquire) < 1 {
            tokio::task::yield_now().await;
        }

        // Waiter B succeeds once a block is available.
        let wb = Arc::clone(&waiters);
        let avail = Arc::clone(&available);
        let b = tokio::spawn(async move {
            allocate_with_buddy_waiter(wb.as_ref(), &no_waiting(), 0, move || {
                (avail.load(AtomicOrdering::Acquire) > 0).then_some(())
            })
            .await
        });
        while waiters.inner.buddy_orders[0].count.load(Ordering::Acquire) < 2 {
            tokio::task::yield_now().await;
        }

        // Deliver to A, then cancel A before it can poll: current_thread
        // runtime with no yield in between, so A never observes the wake.
        available.store(1, AtomicOrdering::Release);
        waiters.inner.buddy_wake(0);
        a.abort();
        let _ = a.await;

        timeout(Duration::from_secs(5), b)
            .await
            .expect("recovered wake never reached the next waiter")
            .unwrap();
    }

    /// Two waiters that always fail, with a run of 32 tombstones between
    /// them. Each free must cause one retry only. A retry
    /// makes two failed attempts: one before the waiter registers again and one
    /// after. The first woken waiter re-queues behind the other waiter, and its
    /// registration removes the run of tombstones. A free must not fan out
    /// into more wakes among the parked waiters.
    #[tokio::test(flavor = "current_thread")]
    async fn buddy_each_free_causes_one_retry_with_tombstones_queued() {
        let waiters = Arc::new(NotifyWaiters::new(1));
        let retries = Arc::new(AtomicUsize::new(0));
        let spawn_failing = |waiters: &Arc<NotifyWaiters>| {
            let w = Arc::clone(waiters);
            let r = Arc::clone(&retries);
            tokio::spawn(async move {
                allocate_with_buddy_waiter(w.as_ref(), &no_waiting(), 0, move || {
                    r.fetch_add(1, AtomicOrdering::Relaxed);
                    None::<()>
                })
                .await
            })
        };
        let slot = &waiters.inner.buddy_orders[0];

        let first = spawn_failing(&waiters);
        while slot.count.load(Ordering::Acquire) < 1 {
            tokio::task::yield_now().await;
        }
        // The live head stops the prefix removal, so these cancellations stay in
        // the queue as tombstones.
        let tombstones = 32;
        for _ in 0..tombstones {
            let mut registration = waiters.buddy_register(0);
            Pin::new(&mut registration).prepare();
            drop(registration);
        }
        let second = spawn_failing(&waiters);
        while slot.count.load(Ordering::Acquire) < 2 {
            tokio::task::yield_now().await;
        }
        assert_eq!(slot.queue.lock().unwrap().len(), tombstones + 2);
        let baseline = retries.load(AtomicOrdering::Relaxed);

        for free in 1..=6 {
            waiters.inner.buddy_wake(0);
            for _ in 0..200 {
                tokio::task::yield_now().await;
            }
            assert_eq!(
                retries.load(AtomicOrdering::Relaxed) - baseline,
                2 * free,
                "free {free} did not cause exactly one retry"
            );
            assert_eq!(slot.count.load(Ordering::Acquire), 2);
            assert_eq!(slot.queue.lock().unwrap().len(), 2);
        }

        first.abort();
        second.abort();
    }

    /// End-to-end tests where a woken waiter does not take the block. A run of
    /// cancelled waiters is between it and the next live waiter. The free that
    /// follows, or the wake recovered from the cancelled waiter, must reach the
    /// live waiter with no additional free.
    #[cfg(not(loom))]
    mod buddy_tombstone_run {
        use tokio::task::JoinHandle;

        use super::*;

        const BLOCK: usize = 8192;

        fn nz(n: usize) -> NonZeroUsize {
            NonZeroUsize::new(n).unwrap()
        }

        fn spawn_waiter(arena: &AsyncBuddyArena) -> JoinHandle<()> {
            let arena = arena.clone();
            tokio::spawn(async move {
                drop(arena.allocate_async(nz(BLOCK)).await.unwrap());
            })
        }

        // A waiter that parks records two failed allocations, one before it
        // queues and one after. A woken waiter that loses its block parks again
        // with the same two failures. Each wait below must count both, or it
        // ends before the last waiter queues.
        const PARK_FAILURES: u64 = 2;

        async fn wait_for_failures(arena: &AsyncBuddyArena, expected: u64) {
            while arena.metrics().allocations_failed < expected {
                tokio::task::yield_now().await;
            }
        }

        /// Queue `[live, n cancelled, live]` behind a held single-block arena.
        async fn stage(n: usize) -> (AsyncBuddyArena, Buffer, JoinHandle<()>, JoinHandle<()>) {
            let arena =
                BuddyArena::builder(BuddyGeometry::exact(nz(BLOCK), nz(BLOCK / 2)).unwrap())
                    .build_async()
                    .unwrap();
            let held = arena.allocate(nz(BLOCK)).unwrap();

            let first = spawn_waiter(&arena);
            wait_for_failures(&arena, PARK_FAILURES).await;
            let cancelled: Vec<_> = (0..n).map(|_| spawn_waiter(&arena)).collect();
            wait_for_failures(&arena, PARK_FAILURES * (n as u64 + 1)).await;
            for handle in &cancelled {
                handle.abort();
            }
            for handle in cancelled {
                assert!(handle.await.unwrap_err().is_cancelled());
            }
            let live = spawn_waiter(&arena);
            wait_for_failures(&arena, PARK_FAILURES * (n as u64 + 2)).await;
            (arena, held, first, live)
        }

        /// A sync allocation takes the block before the woken waiter. The
        /// waiter re-queues at the back, and its registration removes the run.
        /// The free of that sync allocation must reach the other live waiter.
        #[tokio::test(flavor = "current_thread")]
        async fn requeued_waiter_does_not_strand_successor() {
            for n in [8, 64] {
                let (arena, held, first, live) = stage(n).await;

                drop(held);
                let stolen = arena.allocate(nz(BLOCK)).unwrap();
                wait_for_failures(&arena, PARK_FAILURES * (n as u64 + 3)).await;
                drop(stolen);

                timeout(Duration::from_secs(2), live)
                    .await
                    .unwrap_or_else(|_| panic!("waiter behind {n} cancellations stranded"))
                    .unwrap();
                timeout(Duration::from_secs(2), first)
                    .await
                    .expect("re-queued waiter never served")
                    .unwrap();
            }
        }

        /// The test cancels the woken waiter before it polls. The wake that its
        /// drop recovers must reach the waiter behind the run.
        #[tokio::test(flavor = "current_thread")]
        async fn cancelled_delivery_reaches_successor() {
            for n in [8, 64] {
                let (_arena, held, first, live) = stage(n).await;

                drop(held);
                first.abort();
                assert!(first.await.unwrap_err().is_cancelled());

                timeout(Duration::from_secs(2), live)
                    .await
                    .unwrap_or_else(|_| panic!("waiter behind {n} cancellations stranded"))
                    .unwrap();
            }
        }
    }

    // -- Fairness regression tests --

    /// Under repeated small frees, a large waiter must eventually be served
    /// (not starved indefinitely). This tests the scoring system's time-based
    /// priority escalation.
    #[tokio::test(flavor = "current_thread")]
    async fn buddy_fairness_large_not_starved_by_repeated_small() {
        let waiters = CountingWaiters::new(5);
        let arena = Arc::new(
            BuddyArena::builder(
                BuddyGeometry::exact(
                    NonZeroUsize::new(8192).unwrap(),
                    NonZeroUsize::new(512).unwrap(),
                )
                .unwrap(),
            )
            .build_async_with(waiters.clone())
            .unwrap(),
        );

        // Fill the arena with small blocks
        let mut bufs = Vec::new();
        while let Ok(buf) = arena.allocate(NonZeroUsize::new(512).unwrap()) {
            bufs.push(buf);
        }

        // Large waiter wants 4096
        let base = waiters.registrations();
        let arena_large = Arc::clone(&arena);
        let large_handle = tokio::spawn(async move {
            arena_large
                .allocate_async(NonZeroUsize::new(4096).unwrap())
                .await
                .unwrap()
                .capacity()
        });
        waiters.wait_for_registrations(base + 1).await;

        // Small waiter wants 512
        let arena_small = Arc::clone(&arena);
        let (small_done_tx, small_done_rx) = tokio::sync::oneshot::channel::<()>();
        let small_handle = tokio::spawn(async move {
            let buf = arena_small
                .allocate_async(NonZeroUsize::new(512).unwrap())
                .await
                .unwrap();
            let cap = buf.capacity();
            // Hold until signaled
            small_done_rx.await.ok();
            drop(buf);
            cap
        });
        waiters.wait_for_registrations(base + 2).await;

        // Free blocks one at a time. On current_thread, yield_now() is
        // deterministic: each yield gives the woken task exactly one poll
        // cycle to process its allocation attempt before the next free.
        for buf in bufs.drain(..) {
            drop(buf);
            tokio::task::yield_now().await;
        }

        // Signal small to release its buffer
        small_done_tx.send(()).ok();

        let large_cap = timeout(Duration::from_secs(5), large_handle)
            .await
            .expect("large waiter must not starve")
            .expect("task should not panic");
        assert_eq!(large_cap, 4096);

        let small_cap = timeout(Duration::from_secs(2), small_handle)
            .await
            .expect("small waiter should complete")
            .expect("task should not panic");
        assert_eq!(small_cap, 512);
    }

    /// Mixed small/large free patterns over many iterations should serve
    /// all waiters without deadlock.
    #[tokio::test]
    async fn buddy_fairness_mixed_sizes_no_deadlock() {
        let waiters = CountingWaiters::new(5);
        let arena = Arc::new(
            BuddyArena::builder(
                BuddyGeometry::exact(
                    NonZeroUsize::new(8192).unwrap(),
                    NonZeroUsize::new(512).unwrap(),
                )
                .unwrap(),
            )
            .build_async_with(waiters.clone())
            .unwrap(),
        );

        for round in 0..10 {
            let size = if round % 2 == 0 { 2048 } else { 512 };
            // The round fills the arena with blocks of its size, so the request
            // must wait for the free of one of them.
            let mut held = Vec::new();
            while let Ok(buf) = arena.allocate(NonZeroUsize::new(size).unwrap()) {
                held.push(buf);
            }

            let baseline = waiters.registrations();
            let a = Arc::clone(&arena);
            let handle = tokio::spawn(async move {
                a.allocate_async(NonZeroUsize::new(size).unwrap())
                    .await
                    .unwrap()
                    .capacity()
            });

            waiters.wait_for_registrations(baseline + 1).await;
            drop(held.pop());

            let cap = timeout(Duration::from_secs(2), handle)
                .await
                .expect("waiter should not deadlock")
                .expect("task should not panic");
            assert_eq!(cap, size);
            drop(held);
        }
    }

    #[cfg(not(loom))]
    mod buddy_cancellation {
        use super::*;

        fn register_at(waiters: &NotifyWaiters, order: usize, timestamp: u64) -> BuddyRegistration {
            let mut registration = waiters.buddy_register(order);
            registration.entry = None;
            let entry = registration.pending_entry.as_mut().unwrap();
            Arc::get_mut(entry).unwrap().timestamp = timestamp;
            registration.entry = Some(Arc::clone(entry));
            Pin::new(&mut registration).prepare();
            registration
        }

        fn cancel(registration: &mut Option<BuddyRegistration>, revoke: bool) {
            if revoke {
                Pin::new(registration.as_mut().unwrap()).revoke();
            } else {
                drop(registration.take());
            }
        }

        fn assert_slot(waiters: &NotifyWaiters, count: usize, timestamp: u64) {
            let slot = &waiters.inner.buddy_orders[0];
            assert_eq!(slot.count.load(Ordering::Acquire), count);
            assert_eq!(slot.head_timestamp.load(AtomicOrdering::Acquire), timestamp);
        }

        fn queue_len(waiters: &NotifyWaiters, order: usize) -> usize {
            waiters.inner.buddy_orders[order]
                .queue
                .lock()
                .unwrap()
                .len()
        }

        fn head_state(waiters: &NotifyWaiters) -> u8 {
            waiters.inner.buddy_orders[0].queue.lock().unwrap()[0]
                .state
                .load(AtomicOrdering::Acquire)
        }

        struct HeadCancelled {
            waiters: NotifyWaiters,
            next: BuddyRegistration,
            competitor: BuddyRegistration,
        }

        fn cancel_head(revoke: bool) -> HeadCancelled {
            let waiters = NotifyWaiters::new(2);
            let mut head = Some(register_at(&waiters, 0, 100_000));
            let next = register_at(&waiters, 0, 900_000);
            let competitor = register_at(&waiters, 1, 500_000);
            assert_eq!(waiters.inner.score_orders(1), [0, 1]);

            cancel(&mut head, revoke);

            // The cancellation takes no lock, so the revoked head and its
            // timestamp stay. The stale timestamp keeps order 0 first.
            assert_slot(&waiters, 1, 100_000);
            assert_eq!(queue_len(&waiters, 0), 2);
            assert_eq!(head_state(&waiters), REVOKED);
            assert_eq!(waiters.inner.score_orders(1), [0, 1]);
            drop(head);
            assert_slot(&waiters, 1, 100_000);
            assert_eq!(queue_len(&waiters, 0), 2);
            HeadCancelled {
                waiters,
                next,
                competitor,
            }
        }

        fn head_cancellation_then_prepare(revoke: bool) {
            let HeadCancelled {
                waiters,
                mut next,
                competitor: _competitor,
            } = cancel_head(revoke);

            let _late = register_at(&waiters, 0, 950_000);

            assert_slot(&waiters, 2, 900_000);
            assert_eq!(queue_len(&waiters, 0), 2);
            assert_eq!(waiters.inner.score_orders(1), [1, 0]);
            waiters.inner.buddy_wake(0);
            assert_eq!(next.rx.as_mut().unwrap().try_recv(), Ok(0));
            assert_slot(&waiters, 1, 950_000);
            assert_eq!(queue_len(&waiters, 0), 1);
        }

        fn head_cancellation_then_wake(revoke: bool) {
            let HeadCancelled {
                waiters,
                mut next,
                competitor: _competitor,
            } = cancel_head(revoke);

            waiters.inner.buddy_wake(0);

            assert_eq!(next.rx.as_mut().unwrap().try_recv(), Ok(0));
            assert_slot(&waiters, 0, NO_WAITERS_TIMESTAMP);
            assert_eq!(queue_len(&waiters, 0), 0);
            assert_eq!(waiters.inner.score_orders(1), [1]);
        }

        #[test]
        fn revoke_head_keeps_stale_timestamp_until_prepare() {
            head_cancellation_then_prepare(true);
        }

        #[test]
        fn drop_head_keeps_stale_timestamp_until_prepare() {
            head_cancellation_then_prepare(false);
        }

        #[test]
        fn revoke_head_keeps_stale_timestamp_until_wake() {
            head_cancellation_then_wake(true);
        }

        #[test]
        fn drop_head_keeps_stale_timestamp_until_wake() {
            head_cancellation_then_wake(false);
        }

        fn nonhead_cancellation(revoke: bool) {
            let waiters = NotifyWaiters::new(1);
            let _head = register_at(&waiters, 0, 100);
            let mut middle = Some(register_at(&waiters, 0, 100));
            let _tail = register_at(&waiters, 0, 300);

            cancel(&mut middle, revoke);

            assert_slot(&waiters, 2, 100);
            let queue = waiters.inner.buddy_orders[0].queue.lock().unwrap();
            assert_eq!(queue.len(), 3, "nonhead cancellation should stay lazy");
            assert_eq!(queue[1].state.load(AtomicOrdering::Acquire), REVOKED);
            drop(queue);
            drop(middle);
            assert_slot(&waiters, 2, 100);
        }

        #[test]
        fn revoke_nonhead_preserves_timestamp() {
            nonhead_cancellation(true);
        }

        #[test]
        fn drop_nonhead_preserves_timestamp() {
            nonhead_cancellation(false);
        }

        fn cancel_last(revoke: bool) -> (NotifyWaiters, Option<BuddyRegistration>) {
            let waiters = NotifyWaiters::new(1);
            let mut last = Some(register_at(&waiters, 0, 100));

            cancel(&mut last, revoke);

            assert_slot(&waiters, 0, 100);
            assert_eq!(queue_len(&waiters, 0), 1);
            assert_eq!(head_state(&waiters), REVOKED);
            // A zero count keeps the stale timestamp out of scoring.
            assert!(waiters.inner.score_orders(0).is_empty());
            (waiters, last)
        }

        fn last_cancellation_then_prepare(revoke: bool) {
            let (waiters, last) = cancel_last(revoke);

            let _replacement = register_at(&waiters, 0, 200);

            assert_slot(&waiters, 1, 200);
            assert_eq!(queue_len(&waiters, 0), 1);
            assert_eq!(waiters.inner.score_orders(0), [0]);
            drop(last);
            assert_slot(&waiters, 1, 200);
            assert_eq!(queue_len(&waiters, 0), 1);
        }

        fn last_cancellation_then_wake(revoke: bool) {
            let (waiters, _last) = cancel_last(revoke);

            // Scoring skips the order because its count is zero. The wake
            // does not visit the queue, so the revoked entry stays.
            waiters.inner.buddy_wake(0);

            assert_slot(&waiters, 0, 100);
            assert_eq!(queue_len(&waiters, 0), 1);
            let mut replacement = register_at(&waiters, 0, 200);
            assert_slot(&waiters, 1, 200);
            assert_eq!(queue_len(&waiters, 0), 1);
            waiters.inner.buddy_wake(0);
            assert_eq!(replacement.rx.as_mut().unwrap().try_recv(), Ok(0));
            assert_slot(&waiters, 0, NO_WAITERS_TIMESTAMP);
            assert_eq!(queue_len(&waiters, 0), 0);
        }

        #[test]
        fn revoke_last_keeps_stale_timestamp_until_prepare() {
            last_cancellation_then_prepare(true);
        }

        #[test]
        fn drop_last_keeps_stale_timestamp_until_prepare() {
            last_cancellation_then_prepare(false);
        }

        #[test]
        fn revoke_last_is_skipped_by_wake() {
            last_cancellation_then_wake(true);
        }

        #[test]
        fn drop_last_is_skipped_by_wake() {
            last_cancellation_then_wake(false);
        }

        const CHAIN: usize = 16;

        fn cancel_head_of_tombstone_chain(revoke: bool) -> (NotifyWaiters, BuddyRegistration) {
            let waiters = NotifyWaiters::new(1);
            let mut head = Some(register_at(&waiters, 0, 100));
            // The tombstone timestamps are older than every live timestamp, so
            // a timestamp read from a tombstone fails the assertions.
            for timestamp in 0..CHAIN {
                let mut tombstone = Some(register_at(&waiters, 0, timestamp as u64));
                cancel(&mut tombstone, revoke);
            }
            let survivor = register_at(&waiters, 0, 300);
            assert_slot(&waiters, 2, 100);
            assert_eq!(queue_len(&waiters, 0), CHAIN + 2);

            cancel(&mut head, revoke);

            assert_slot(&waiters, 1, 100);
            assert_eq!(queue_len(&waiters, 0), CHAIN + 2);
            assert_eq!(head_state(&waiters), REVOKED);
            drop(head);
            assert_slot(&waiters, 1, 100);
            assert_eq!(queue_len(&waiters, 0), CHAIN + 2);
            (waiters, survivor)
        }

        fn tombstone_chain_then_prepare(revoke: bool) {
            let (waiters, mut survivor) = cancel_head_of_tombstone_chain(revoke);

            let _late = register_at(&waiters, 0, 400);

            assert_slot(&waiters, 2, 300);
            assert_eq!(queue_len(&waiters, 0), 2);
            assert_eq!(waiters.inner.score_orders(0), [0]);
            waiters.inner.buddy_wake(0);
            assert_eq!(survivor.rx.as_mut().unwrap().try_recv(), Ok(0));
            assert_slot(&waiters, 1, 400);
            assert_eq!(queue_len(&waiters, 0), 1);
        }

        fn tombstone_chain_then_wake(revoke: bool) {
            let (waiters, mut survivor) = cancel_head_of_tombstone_chain(revoke);

            waiters.inner.buddy_wake(0);

            assert_eq!(survivor.rx.as_mut().unwrap().try_recv(), Ok(0));
            assert_slot(&waiters, 0, NO_WAITERS_TIMESTAMP);
            assert_eq!(queue_len(&waiters, 0), 0);
        }

        #[test]
        fn revoke_head_keeps_tombstone_chain_until_prepare() {
            tombstone_chain_then_prepare(true);
        }

        #[test]
        fn drop_head_keeps_tombstone_chain_until_prepare() {
            tombstone_chain_then_prepare(false);
        }

        #[test]
        fn revoke_head_keeps_tombstone_chain_until_wake() {
            tombstone_chain_then_wake(true);
        }

        #[test]
        fn drop_head_keeps_tombstone_chain_until_wake() {
            tombstone_chain_then_wake(false);
        }

        /// The recovery must close the channel before it reads. If it only
        /// reads, a send can complete after the read, and the receiver drop
        /// then discards the value.
        #[test]
        fn unused_wake_recovery_closes_the_channel_before_the_read() {
            let (tx, mut rx) = oneshot::channel();
            assert_eq!(take_unused_wake(&mut rx), None);
            assert_eq!(tx.send(7), Err(7), "a send after the recovery must fail");
        }

        #[test]
        fn unused_wake_recovery_returns_a_delivered_wake() {
            let (tx, mut rx) = oneshot::channel();
            tx.send(7).unwrap();
            assert_eq!(take_unused_wake(&mut rx), Some(7));
        }

        /// One thread runs a wake while another thread drops the head of the
        /// queue. In each order of events, the waiter behind the head must get
        /// the wake. The spin delays move the drop across the wake, because
        /// the window between the claim of the head and the send is a few
        /// instructions wide. The run ends after `ROUNDS` rounds or after
        /// `BUDGET`, so a machine with few free cores does fewer rounds. Miri
        /// has its own scheduler, and a small number of rounds is sufficient
        /// for its data race checks.
        #[test]
        fn drop_that_races_a_wake_does_not_lose_the_wake() {
            const ROUNDS: usize = if cfg!(miri) { 200 } else { 100_000 };
            const BUDGET: Duration = Duration::from_secs(2);
            const DROP_DELAYS: usize = 128;
            const WAKE_DELAYS: usize = 4;
            const WAKE_DELAY_STEP: usize = 32;
            const SPINS_BEFORE_YIELD: usize = 10_000;

            fn spin(count: usize) {
                for _ in 0..count {
                    core::hint::spin_loop();
                }
            }

            // Returns false if `stop` becomes true before `ready`. A thread
            // that panics makes `stop` true for the other thread, so no wait
            // continues without end.
            fn wait_until(ready: impl Fn() -> bool, stop: impl Fn() -> bool) -> bool {
                let mut spins = 0;
                loop {
                    if ready() {
                        return true;
                    }
                    if stop() {
                        return false;
                    }
                    if spins < SPINS_BEFORE_YIELD {
                        spins += 1;
                        core::hint::spin_loop();
                    } else {
                        std::thread::yield_now();
                    }
                }
            }

            struct StopOnDrop<'a>(&'a AtomicUsize);

            impl Drop for StopOnDrop<'_> {
                fn drop(&mut self) {
                    self.0.store(1, Ordering::Release);
                }
            }

            let handoff: Mutex<Option<BuddyRegistration>> = Mutex::new(None);
            let round = AtomicUsize::new(0);
            let dropped = AtomicUsize::new(0);
            let stop = AtomicUsize::new(0);
            let started = std::time::Instant::now();
            let mut lost = 0;
            std::thread::scope(|scope| {
                let dropper = scope.spawn(|| {
                    for current in 1.. {
                        let published = wait_until(
                            || round.load(Ordering::Acquire) == current,
                            || stop.load(Ordering::Acquire) != 0,
                        );
                        if !published {
                            return;
                        }
                        let head = handoff.lock().unwrap().take();
                        spin(current % DROP_DELAYS);
                        drop(head);
                        dropped.store(current, Ordering::Release);
                    }
                });
                let _stop = StopOnDrop(&stop);
                for current in 1..=ROUNDS {
                    if !cfg!(miri) && started.elapsed() > BUDGET {
                        break;
                    }
                    let waiters = NotifyWaiters::new(1);
                    let head = register_at(&waiters, 0, 100);
                    let mut next = register_at(&waiters, 0, 200);
                    *handoff.lock().unwrap() = Some(head);
                    round.store(current, Ordering::Release);
                    spin(current / DROP_DELAYS % WAKE_DELAYS * WAKE_DELAY_STEP);
                    waiters.inner.buddy_wake(0);
                    let done = wait_until(
                        || dropped.load(Ordering::Acquire) == current,
                        || dropper.is_finished(),
                    );
                    if !done {
                        break;
                    }
                    if next.rx.as_mut().unwrap().try_recv() != Ok(0) {
                        lost += 1;
                    }
                }
            });
            assert_eq!(
                lost, 0,
                "wakes that did not reach the waiter behind the head"
            );
        }

        struct OnWake(Mutex<Option<Box<dyn FnOnce() + Send>>>);

        impl std::task::Wake for OnWake {
            fn wake(self: Arc<Self>) {
                if let Some(callback) = self.0.lock().unwrap().take() {
                    callback();
                }
            }
        }

        #[test]
        fn sender_callbacks_observe_stale_head_and_can_reenter() {
            for revoke in [false, true] {
                let waiters = NotifyWaiters::new(1);
                let mut head = Some(register_at(&waiters, 0, 100));
                let next = Arc::new(Mutex::new(Some(register_at(&waiters, 0, 200))));
                let result = Arc::new(Mutex::new(None));
                let callback_waiters = waiters.clone();
                let callback_result = Arc::clone(&result);
                let callback_next = Arc::clone(&next);
                let waker = std::task::Waker::from(Arc::new(OnWake(Mutex::new(Some(Box::new(
                    move || {
                        let slot = &callback_waiters.inner.buddy_orders[0];
                        let Ok(queue) = slot.queue.try_lock() else {
                            return;
                        };
                        let observed = (
                            slot.count.load(Ordering::Acquire),
                            slot.head_timestamp.load(AtomicOrdering::Acquire),
                            queue.len(),
                        );
                        // The registration below takes the queue lock.
                        drop(queue);
                        drop(callback_next.lock().unwrap().take());
                        let replacement = register_at(&callback_waiters, 0, 300);
                        *callback_result.lock().unwrap() = Some((observed, replacement));
                    },
                ))))));
                let mut cx = Context::from_waker(&waker);
                assert!(Pin::new(head.as_mut().unwrap()).poll(&mut cx).is_pending());

                cancel(&mut head, revoke);

                let result = result.lock().unwrap();
                let (observed, _) = result
                    .as_ref()
                    .expect("callback must run with queue unlocked");
                // The callback runs before any repair, so it sees the
                // decremented count, the timestamp of the revoked head and
                // both entries.
                assert_eq!(*observed, (1, 100, 2));
                assert_slot(&waiters, 1, 300);
                assert_eq!(queue_len(&waiters, 0), 1);
                drop(head);
                assert_slot(&waiters, 1, 300);
                assert_eq!(queue_len(&waiters, 0), 1);
            }
        }

        #[test]
        fn concurrent_updates_during_sender_drop_are_not_overwritten() {
            for revoke in [false, true] {
                let waiters = NotifyWaiters::new(1);
                let mut head = Some(register_at(&waiters, 0, 100));
                let next = register_at(&waiters, 0, 200);
                let (entered_tx, entered_rx) = std::sync::mpsc::channel();
                let (release_tx, release_rx) = std::sync::mpsc::channel();
                let callback_waiters = waiters.clone();
                let waker = std::task::Waker::from(Arc::new(OnWake(Mutex::new(Some(Box::new(
                    move || {
                        let slot = &callback_waiters.inner.buddy_orders[0];
                        let snapshot = slot.queue.try_lock().ok().map(|queue| {
                            (
                                slot.count.load(Ordering::Acquire),
                                slot.head_timestamp.load(AtomicOrdering::Acquire),
                                queue.len(),
                            )
                        });
                        entered_tx.send(snapshot).unwrap();
                        release_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                    },
                ))))));
                let mut cx = Context::from_waker(&waker);
                assert!(Pin::new(head.as_mut().unwrap()).poll(&mut cx).is_pending());

                let cancellation = std::thread::spawn(move || {
                    cancel(&mut head, revoke);
                    head
                });
                let observed = entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                let replacement = if observed.is_some() {
                    drop(next);
                    let mut delivered = register_at(&waiters, 0, 300);
                    waiters.inner.buddy_wake(0);
                    assert_eq!(delivered.rx.as_mut().unwrap().try_recv(), Ok(0));
                    Some(register_at(&waiters, 0, 400))
                } else {
                    None
                };
                release_tx.send(()).unwrap();
                drop(cancellation.join().unwrap());

                assert_eq!(observed, Some((1, 100, 2)));
                // The cancellation stores no timestamp, so the state is the
                // state after the last registration on this thread.
                assert_slot(&waiters, 1, 400);
                assert_eq!(queue_len(&waiters, 0), 1);
                // This cancellation leaves the entry and its timestamp. The zero
                // count keeps the order out of scoring.
                drop(replacement);
                assert_slot(&waiters, 0, 400);
                assert_eq!(queue_len(&waiters, 0), 1);
                assert!(waiters.inner.score_orders(0).is_empty());
            }
        }
    }
}

/// Loom models of the `WaiterEntry` state machine alone. The models examine the
/// LIVE to WOKEN and LIVE to REVOKED transitions, and that only the winner
/// takes the sender. They also examine that the holder that releases its
/// reference last drops the entry. The oneshot channel and tokio are out of
/// scope, because loom cannot see into them. `loom_queue_tests` has the models
/// of the queue.
#[cfg(all(test, loom))]
mod loom_tests {
    use alloc::vec::Vec;

    use loom::thread;

    use super::{Claim, LIVE, REVOKED, WOKEN, WaiterEntry};
    use crate::sync::Arc;
    use crate::sync::atomic::{AtomicUsize, Ordering};

    /// Takes the place of the oneshot sender. It counts drops, so a sender that
    /// the entry hands out two times, or a leaked sender, gives a count other
    /// than 1.
    struct Token(Arc<AtomicUsize>);

    impl Drop for Token {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn entry() -> (Arc<WaiterEntry<Token>>, Arc<AtomicUsize>) {
        let drops = Arc::new(AtomicUsize::new(0));
        let entry = Arc::new(WaiterEntry::new(Token(Arc::clone(&drops)), 0));
        (entry, drops)
    }

    /// Starts one thread per item in `claims`. Each thread claims the given
    /// transition, or for `None` only drops its reference. The function drops
    /// the reference of the caller first, so the thread that releases its
    /// reference last drops the entry. Returns the transition that each thread
    /// won, if any, and the drop count of the payload.
    fn race(claims: &[Option<Claim>]) -> (Vec<Option<Claim>>, usize) {
        let (entry, drops) = entry();
        let handles: Vec<_> = claims
            .iter()
            .map(|&to| {
                let entry = Arc::clone(&entry);
                thread::spawn(move || {
                    let to = to?;
                    entry.claim(to).map(|tx| {
                        drop(tx);
                        to
                    })
                })
            })
            .collect();
        drop(entry);
        let winners = handles.into_iter().map(|h| h.join().unwrap()).collect();
        (winners, drops.load(Ordering::Relaxed))
    }

    #[test]
    fn loom_waiter_entry_wake_vs_cancel_hands_out_sender_once() {
        loom::model(|| {
            let (entry, drops) = entry();
            let wake = {
                let entry = Arc::clone(&entry);
                thread::spawn(move || entry.claim(Claim::Wake).map(drop).is_some())
            };
            let cancel = {
                let entry = Arc::clone(&entry);
                thread::spawn(move || entry.claim(Claim::Revoke).map(drop).is_some())
            };
            let woke = wake.join().unwrap();
            let revoked = cancel.join().unwrap();

            assert!(woke != revoked, "exactly one side must win");
            let expected = if woke { WOKEN } else { REVOKED };
            assert_eq!(entry.state.load(Ordering::Relaxed), expected);
            assert_eq!(drops.load(Ordering::Relaxed), 1);
            assert!(entry.claim(Claim::Wake).is_none());
            assert!(entry.claim(Claim::Revoke).is_none());
            drop(entry);
            assert_eq!(drops.load(Ordering::Relaxed), 1);
        });
    }

    /// Wake, cancel and a holder that only drops its reference. The main thread
    /// releases its reference first, so any of the 3 threads can drop the entry.
    #[test]
    fn loom_waiter_entry_wake_cancel_and_drop() {
        loom::model(|| {
            let (winners, drops) = race(&[Some(Claim::Wake), Some(Claim::Revoke), None]);
            let won: Vec<_> = winners.into_iter().flatten().collect();
            assert_eq!(won.len(), 1, "sender handed out {} times", won.len());
            assert_eq!(drops, 1);
        });
    }

    /// No thread claims the entry. The holder that releases its reference last
    /// drops the entry, and the sender drops one time with it.
    #[test]
    fn loom_waiter_entry_unclaimed_sender_dropped_with_entry() {
        loom::model(|| {
            let (winners, drops) = race(&[None, None]);
            assert!(winners.iter().all(Option::is_none));
            assert_eq!(drops, 1);
        });
    }

    /// Two claims for the same transition. Production code never does this,
    /// because an entry leaves the queue one time only, under the queue lock.
    /// In this case too, `claim` must hand out the sender one time only.
    #[test]
    fn loom_waiter_entry_duplicate_wake_claims_hand_out_once() {
        loom::model(|| {
            let (winners, drops) = race(&[Some(Claim::Wake), Some(Claim::Wake)]);
            assert_eq!(winners.iter().flatten().count(), 1);
            assert_eq!(drops, 1);
        });
    }

    #[test]
    fn loom_waiter_entry_starts_live() {
        loom::model(|| {
            let (entry, drops) = entry();
            assert_eq!(entry.state.load(Ordering::Relaxed), LIVE);
            drop(entry);
            assert_eq!(drops.load(Ordering::Relaxed), 1);
        });
    }
}

#[cfg(all(test, loom))]
mod loom_handoff_tests {
    use alloc::sync::Arc;
    use core::future::Future;
    use core::num::NonZeroUsize;
    use core::pin::pin;
    use core::task::{Context, Waker};
    use std::sync::atomic::{AtomicBool, Ordering as StdOrdering};
    use std::task::Wake;

    use loom::thread;

    use crate::{BuddyArena, BuddyGeometry, Buffer, FixedArena};

    // Loom does not model this flag. Loom runs one thread at a time, so a
    // std atomic is sufficient to report the wake to the main thread.
    #[derive(Default)]
    struct Flag(AtomicBool);

    impl Wake for Flag {
        fn wake(self: Arc<Self>) {
            self.0.store(true, StdOrdering::SeqCst);
        }
    }

    fn size() -> NonZeroUsize {
        NonZeroUsize::new(64).unwrap()
    }

    /// The main thread polls `waiter` one time while a second thread runs
    /// `other`, which makes memory available. After the join, the poll
    /// returned the buffer, or the second thread woke the waiter and a second
    /// poll returns the buffer. A poll that returned `Pending` with no wake
    /// while a sync allocation succeeds is a lost wake. The value that
    /// `other` returns stays alive during these checks.
    fn handoff<R: Send + 'static>(
        other: impl FnOnce() -> R + Send + 'static,
        waiter: impl Future<Output = Buffer>,
        try_allocate: impl Fn() -> Option<Buffer>,
    ) {
        let flag = Arc::new(Flag::default());
        let waker = Waker::from(Arc::clone(&flag));
        let mut cx = Context::from_waker(&waker);
        let mut waiter = pin!(waiter);

        let other = thread::spawn(other);
        let first = waiter.as_mut().poll(&mut cx);
        let _kept = other.join().unwrap();

        if first.is_ready() {
            return;
        }
        if flag.0.load(StdOrdering::SeqCst) {
            assert!(
                waiter.as_mut().poll(&mut cx).is_ready(),
                "the second thread woke the waiter, but the second poll returned Pending"
            );
        } else {
            assert!(
                try_allocate().is_none(),
                "lost wake: the poll returned Pending, no wake came, and the memory is free"
            );
        }
    }

    #[test]
    fn loom_handoff_fixed_free_wakes_concurrent_waiter() {
        loom::model(|| {
            let arena = FixedArena::with_slot_capacity(NonZeroUsize::new(1).unwrap(), size())
                .build_async()
                .unwrap();
            let held = arena.allocate().unwrap();
            handoff(
                move || drop(held),
                arena.allocate_async(),
                || arena.allocate().ok(),
            );
        });
    }

    #[test]
    fn loom_handoff_buddy_free_wakes_concurrent_waiter() {
        loom::model(|| {
            let arena = BuddyArena::builder(BuddyGeometry::exact(size(), size()).unwrap())
                .build_async()
                .unwrap();
            let held = arena.allocate(size()).unwrap();
            handoff(
                move || drop(held),
                async { arena.allocate_async(size()).await.unwrap() },
                || arena.allocate(size()).ok(),
            );
        });
    }

    /// The arena has one block of two units, and an allocation of one unit
    /// has the claim on it. A second thread splits the block for that
    /// allocation while the main thread polls a waiter for one unit. If the
    /// waiter parks, the split must wake it, because the split makes the
    /// other unit available.
    ///
    /// The claim comes before the spawn to keep the model small. The race
    /// between two claims is not a part of the handoff.
    #[test]
    fn loom_handoff_buddy_split_wakes_concurrent_waiter() {
        loom::model(|| {
            let two_units = NonZeroUsize::new(128).unwrap();
            let arena = Arc::new(
                BuddyArena::builder(BuddyGeometry::exact(two_units, size()).unwrap())
                    .build_async()
                    .unwrap(),
            );
            let (order, block_idx) = arena.try_allocate_from_summary(1).unwrap();
            let splitter = Arc::clone(&arena);
            handoff(
                move || splitter.split_down(order, block_idx, 0),
                async { arena.allocate_async(size()).await.unwrap() },
                || arena.allocate(size()).ok(),
            );
        });
    }
}

/// Loom models of one buddy order queue on the production types: the queue
/// lock, the entry states, the waiter count and the head timestamp. Loom does
/// not see into the oneshot channel, so a send or a receive is one step. A
/// cancellation takes no lock. The models examine that it cannot hide a live
/// waiter from the next wake, that a wake that races a cancellation reaches a
/// live waiter, and that the count agrees with the queue when all threads are
/// done.
#[cfg(all(test, loom))]
mod loom_queue_tests {
    use core::pin::Pin;

    use loom::thread;

    use super::{BuddyRegistration, LIVE, NO_WAITERS_TIMESTAMP, NotifyWaiters, WaitRegistration};
    use crate::sync::atomic::Ordering;

    fn register(waiters: &NotifyWaiters) -> BuddyRegistration {
        let mut registration = waiters.buddy_register(0);
        Pin::new(&mut registration).prepare();
        registration
    }

    fn received(registration: &mut BuddyRegistration) -> bool {
        registration.rx.as_mut().unwrap().try_recv().is_ok()
    }

    fn slot_state(waiters: &NotifyWaiters) -> (usize, u64) {
        let slot = &waiters.inner.buddy_orders[0];
        (
            slot.count.load(Ordering::Acquire),
            slot.head_timestamp.load(Ordering::Acquire),
        )
    }

    /// Asserts that the count equals the number of live entries in the queue,
    /// and that scoring sees the order if and only if a live entry is there.
    /// Returns the number of live entries.
    fn assert_consistent(waiters: &NotifyWaiters) -> usize {
        let live = waiters.inner.buddy_orders[0]
            .queue
            .lock()
            .unwrap()
            .iter()
            .filter(|entry| entry.state.load(Ordering::Acquire) == LIVE)
            .count();
        let (count, timestamp) = slot_state(waiters);
        assert_eq!(count, live, "count must equal the live entries");
        if live > 0 {
            assert_ne!(timestamp, NO_WAITERS_TIMESTAMP, "live waiter is hidden");
            assert_eq!(waiters.inner.score_orders(0), [0]);
        } else {
            assert!(waiters.inner.score_orders(0).is_empty());
        }
        live
    }

    /// Asserts that the order has no waiter and no entry left.
    fn assert_empty(waiters: &NotifyWaiters) {
        assert_eq!(slot_state(waiters), (0, NO_WAITERS_TIMESTAMP));
        assert!(
            waiters.inner.buddy_orders[0]
                .queue
                .lock()
                .unwrap()
                .is_empty()
        );
    }

    /// A cancellation of the head races a new registration. The new waiter
    /// must be visible to scoring afterward, and the next wake must reach it.
    #[test]
    fn loom_queue_cancel_vs_register() {
        loom::model(|| {
            let waiters = NotifyWaiters::new(1);
            let head = register(&waiters);
            let cancel = thread::spawn(move || drop(head));
            let register_next = {
                let waiters = waiters.clone();
                thread::spawn(move || register(&waiters))
            };
            cancel.join().unwrap();
            let mut next = register_next.join().unwrap();

            assert_eq!(assert_consistent(&waiters), 1);
            waiters.inner.buddy_wake(0);
            assert!(received(&mut next));
            assert_empty(&waiters);
        });
    }

    /// A cancellation of the head races a wake. In each order of events the
    /// wake must reach the waiter behind the head: directly, after a failed
    /// send to the cancelled head, or through the drop of the head, which
    /// forwards a wake that it got and did not use.
    #[test]
    fn loom_queue_cancel_vs_wake() {
        loom::model(|| {
            let waiters = NotifyWaiters::new(1);
            let head = register(&waiters);
            let mut next = register(&waiters);
            let cancel = thread::spawn(move || drop(head));
            let wake = {
                let waiters = waiters.clone();
                thread::spawn(move || waiters.inner.buddy_wake(0))
            };
            cancel.join().unwrap();
            wake.join().unwrap();

            assert!(received(&mut next), "wake did not reach the live waiter");
            assert_eq!(assert_consistent(&waiters), 0);
            assert_empty(&waiters);
        });
    }

    /// A revoke of the head, the drop of a second waiter and a new
    /// registration race. One live waiter remains. It must be visible, and
    /// the next wake must reach it past the revoked entries.
    #[test]
    fn loom_queue_two_cancels_vs_register() {
        loom::model(|| {
            let waiters = NotifyWaiters::new(1);
            let mut first = register(&waiters);
            let second = register(&waiters);
            let revoke = thread::spawn(move || {
                Pin::new(&mut first).revoke();
                first
            });
            let cancel = thread::spawn(move || drop(second));
            let register_last = {
                let waiters = waiters.clone();
                thread::spawn(move || register(&waiters))
            };
            let first = revoke.join().unwrap();
            cancel.join().unwrap();
            let mut last = register_last.join().unwrap();

            assert_eq!(assert_consistent(&waiters), 1);
            drop(first);
            assert_eq!(assert_consistent(&waiters), 1);
            waiters.inner.buddy_wake(0);
            assert!(received(&mut last));
            assert_empty(&waiters);
        });
    }

    /// A cancellation of the head, a new registration and a wake race. The
    /// wake can go to the new waiter or find no waiter. If the new waiter did
    /// not get it, that waiter must be visible, and one more wake must reach
    /// it.
    #[test]
    fn loom_queue_cancel_register_wake() {
        loom::model(|| {
            let waiters = NotifyWaiters::new(1);
            let head = register(&waiters);
            let cancel = thread::spawn(move || drop(head));
            let register_next = {
                let waiters = waiters.clone();
                thread::spawn(move || register(&waiters))
            };
            let wake = {
                let waiters = waiters.clone();
                thread::spawn(move || waiters.inner.buddy_wake(0))
            };
            cancel.join().unwrap();
            let mut next = register_next.join().unwrap();
            wake.join().unwrap();

            if !received(&mut next) {
                assert_eq!(assert_consistent(&waiters), 1);
                waiters.inner.buddy_wake(0);
                assert!(received(&mut next), "second wake did not reach the waiter");
            }
            assert_eq!(assert_consistent(&waiters), 0);
            assert_empty(&waiters);
        });
    }
}
