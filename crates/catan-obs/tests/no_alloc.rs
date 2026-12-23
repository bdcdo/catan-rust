//! Logging, counting, viewing, encoding and sampling touch no heap.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use catan_core::rng;
use catan_obs::{EncodeOptions, GraphObs, ObserverView, encode};
use common::Game;

struct Counting;

thread_local! {
    // Per thread, so the harness's own threads are not counted.
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|n| n.set(n.get() + 1));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

#[test]
fn a_whole_game_allocates_nothing() {
    let mut g = Game::new(9);
    let mut obs = GraphObs::new();
    let mut random = rng::seed_state(9);
    let allocations = || ALLOCATIONS.with(Cell::get);
    // The counter does count.
    let idle = allocations();
    drop(std::hint::black_box(Box::new(0u64)));
    assert_eq!(allocations() - idle, 1);

    let before = allocations();
    let mut plies = 0u32;
    while g.step().is_some() {
        let seat = g.state.current;
        let view = ObserverView::of(&g.state, seat);
        let tracker = &g.trackers[seat as usize];
        encode(
            &view,
            &g.board,
            tracker,
            EncodeOptions::default(),
            obs.as_mut(),
        );
        std::hint::black_box(tracker.determinize(&view, &g.board, &mut random));
        plies += 1;
    }
    assert_eq!(allocations() - before, 0);
    assert!(plies > 500);
}
