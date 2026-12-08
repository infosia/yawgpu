//! Driver-independent save/bind/restore protocol.

use crate::HalError;

/// Restores the saved binding only if entering the scope changed it.
pub(super) struct ScopedCurrent<S, F: FnMut(S) -> Result<(), HalError>> {
    /// Saved binding, absent when the target was already current.
    previous: Option<S>,
    /// Backend operation used for both binding and restoration.
    bind: F,
}

impl<S: PartialEq, F: FnMut(S) -> Result<(), HalError>> ScopedCurrent<S, F> {
    /// Binds the target if needed; failure prevents entry into the GL work scope.
    pub(super) fn new(previous: S, target: S, bind: F) -> Result<Self, HalError> {
        if previous == target {
            return Ok(Self {
                previous: None,
                bind,
            });
        }
        let mut guard = Self {
            previous: Some(previous),
            bind,
        };
        // WGL can detach the previous context even when binding the target fails.
        // Arm restoration first so every return path preserves the caller's state.
        (guard.bind)(target)?;
        Ok(guard)
    }
}

impl<S, F: FnMut(S) -> Result<(), HalError>> Drop for ScopedCurrent<S, F> {
    /// Restores before the surrounding context lock is released, including unwinding.
    fn drop(&mut self) {
        if let Some(previous) = self.previous.take() {
            let _ = (self.bind)(previous);
        }
    }
}

/// Binds an EGL context for one scope, preserving the caller's display and drawables.
pub(super) fn egl_current(
    egl: &super::egl::EglInstance,
    display: super::egl::EglDisplay,
    surface: super::egl::EglSurface,
    context: super::egl::EglContext,
) -> Result<impl Drop + '_, HalError> {
    if super::exit_guard::driver_teardown_started() {
        return Err(HalError::QueueSubmissionFailed {
            backend: super::BACKEND,
            message: "GLES context is unusable: the EGL driver unloaded during process exit".into(),
        });
    }
    let previous = (
        egl.get_current_display().unwrap_or(display),
        egl.get_current_surface(khronos_egl::DRAW),
        egl.get_current_surface(khronos_egl::READ),
        egl.get_current_context(),
    );
    let target = (display, Some(surface), Some(surface), Some(context));
    ScopedCurrent::new(previous, target, |(display, draw, read, context)| {
        egl.make_current(display, draw, read, context).map_err(|_| {
            HalError::QueueSubmissionFailed {
                backend: super::BACKEND,
                message: "eglMakeCurrent failed".into(),
            }
        })
    })
}

/// Tests the binding protocol without loading a GL driver.
#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    /// Equal bindings must perform neither a bind nor a restore.
    #[test]
    fn equal_state_skips_both_calls() {
        let calls = RefCell::new(Vec::new());
        let guard = ScopedCurrent::new(7, 7, |state| {
            calls.borrow_mut().push(state);
            Ok(())
        })
        .unwrap();
        drop(guard);
        assert!(calls.borrow().is_empty());
    }

    /// Both no-context and foreign-context states are restored after work.
    #[test]
    fn changed_state_restores_saved_binding_on_early_return() {
        for saved in [None, Some((1, 2, 3, 4))] {
            let target = Some((5, 6, 7, 8));
            let calls = RefCell::new(Vec::new());
            let result: Result<(), HalError> = (|| {
                let _guard = ScopedCurrent::new(saved, target, |state| {
                    calls.borrow_mut().push(state);
                    Ok(())
                })?;
                assert_eq!(*calls.borrow(), [target]);
                Err(HalError::DeviceCreationFailed { backend: "test" })
            })();
            assert!(result.is_err());
            assert_eq!(*calls.borrow(), [target, saved]);
        }
    }

    /// A failed bind skips GL cleanup (R3), but still repairs the caller's binding.
    #[test]
    fn failed_bind_skips_work_and_restores_previous_state() {
        let calls = RefCell::new(Vec::new());
        let mut deleted = false;
        if let Ok(_guard) = ScopedCurrent::new(1, 2, |state| {
            calls.borrow_mut().push(state);
            Err(HalError::DeviceCreationFailed { backend: "test" })
        }) {
            deleted = true;
        }
        assert!(!deleted);
        assert_eq!(*calls.borrow(), [2, 1]);
    }

    /// Restore failures are deliberately ignored.
    #[test]
    fn failed_restore_is_ignored() {
        let calls = RefCell::new(Vec::new());
        let guard = ScopedCurrent::new(1, 2, |state| {
            calls.borrow_mut().push(state);
            if state == 1 {
                Err(HalError::DeviceCreationFailed { backend: "test" })
            } else {
                Ok(())
            }
        })
        .unwrap();
        drop(guard);
        assert_eq!(*calls.borrow(), [2, 1]);
    }
}
