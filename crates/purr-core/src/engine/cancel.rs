use std::{
    fmt,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use parking_lot::Mutex;

/// Asks a running transcription to stop; every clone shares the same request.
#[derive(Debug, Clone, Default)]
pub struct CancelToken {
    shared: Arc<Shared>,
}

#[derive(Debug, Default)]
struct Shared {
    cancelled: AtomicBool,
    listeners: Mutex<Listeners>,
}

#[derive(Default)]
struct Listeners {
    next: u64,
    waiting: Vec<(u64, Box<dyn FnOnce() + Send>)>,
}

impl fmt::Debug for Listeners {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Listeners")
            .field("waiting", &self.waiting.len())
            .finish_non_exhaustive()
    }
}

/// A callback waiting for a cancellation; dropping it forgets the callback.
#[must_use = "the callback is forgotten when this is dropped"]
#[derive(Debug)]
pub struct CancelListener {
    shared: Arc<Shared>,
    id: Option<u64>,
}

impl Drop for CancelListener {
    fn drop(&mut self) {
        if let Some(id) = self.id {
            self.shared
                .listeners
                .lock()
                .waiting
                .retain(|(waiting, _)| *waiting != id);
        }
    }
}

impl CancelToken {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.shared.cancelled.store(true, Ordering::Release);
        let waiting = std::mem::take(&mut self.shared.listeners.lock().waiting);
        for (_, notify) in waiting {
            notify();
        }
    }

    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.shared.cancelled.load(Ordering::Acquire)
    }

    /// Runs `notify` once when the token is cancelled, at once if it already is. This is how an
    /// engine that polls a flag of its own learns of the request.
    pub fn on_cancel(&self, notify: impl FnOnce() + Send + 'static) -> CancelListener {
        let mut listeners = self.shared.listeners.lock();
        let id = if self.is_cancelled() {
            drop(listeners);
            notify();
            None
        } else {
            let id = listeners.next;
            listeners.next += 1;
            listeners.waiting.push((id, Box::new(notify)));
            Some(id)
        };
        CancelListener {
            shared: Arc::clone(&self.shared),
            id,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use super::*;

    fn counter() -> (Arc<AtomicUsize>, impl FnOnce() + Send + 'static) {
        let count = Arc::new(AtomicUsize::new(0));
        let called = Arc::clone(&count);
        (count, move || {
            called.fetch_add(1, Ordering::Relaxed);
        })
    }

    #[test]
    fn a_clone_sees_the_cancellation() {
        let token = CancelToken::new();
        let clone = token.clone();
        assert!(!clone.is_cancelled());
        token.cancel();
        assert!(clone.is_cancelled());
    }

    #[test]
    fn a_listener_hears_a_cancellation_once() {
        let token = CancelToken::new();
        let (count, notify) = counter();
        let _listener = token.on_cancel(notify);
        assert_eq!(count.load(Ordering::Relaxed), 0);
        let clone = token.clone();
        clone.cancel();
        token.cancel();
        assert_eq!(count.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn a_listener_of_a_cancelled_token_hears_it_at_once() {
        let token = CancelToken::new();
        token.cancel();
        let (count, notify) = counter();
        let _listener = token.on_cancel(notify);
        assert_eq!(count.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn a_dropped_listener_hears_nothing() {
        let token = CancelToken::new();
        let (dropped, notify_dropped) = counter();
        let (kept, notify_kept) = counter();
        drop(token.on_cancel(notify_dropped));
        let _listener = token.on_cancel(notify_kept);
        token.cancel();
        assert_eq!(dropped.load(Ordering::Relaxed), 0);
        assert_eq!(kept.load(Ordering::Relaxed), 1);
    }
}
