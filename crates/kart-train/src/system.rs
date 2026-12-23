//! Keeping the computer usable while it trains.

/// Run this process below normal priority, so that games and viewers stay smooth.
pub fn lower_priority() {
    #[cfg(windows)]
    {
        const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x4000;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn SetPriorityClass(process: *mut std::ffi::c_void, class: u32) -> i32;
        }
        // SAFETY: both functions are used as Windows declares them, and the handle of the
        // current process is always valid.
        unsafe { SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS) };
    }
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn nice(increment: std::ffi::c_int) -> std::ffi::c_int;
        }
        // SAFETY: `nice` takes any number and only changes the priority of this process.
        unsafe { nice(10) };
    }
}

/// Half of the processors: the rest are left for whatever else is running.
pub fn default_threads() -> u16 {
    std::thread::available_parallelism().map_or(1, |count| (count.get() / 2).clamp(1, 64) as u16)
}
