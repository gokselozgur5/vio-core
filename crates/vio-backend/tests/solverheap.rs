use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::env::consts;
use std::hint::black_box;
use std::process::Command;

use vio_backend::{
    DensePrior, FrameHandle, InertialFactor, KeyframeWindow, LmOptions, NavigationState,
    NormalEquations, RobustLoss, WindowError,
};
use vio_imu::{ImuNoise, MotionSample};
use vio_math::{Matrix, Se3, Vec3};

struct CountingAlloc;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
    static TRACKING: Cell<bool> = const { Cell::new(false) };
}

fn count_allocation() {
    let _ = TRACKING.try_with(|tracking| {
        if tracking.get() {
            let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
        }
    });
}

fn start_tracking() {
    ALLOCATIONS.with(|count| count.set(0));
    TRACKING.with(|tracking| tracking.set(true));
}

fn stop_tracking() -> usize {
    TRACKING.with(|tracking| tracking.set(false));
    ALLOCATIONS.with(Cell::get)
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count_allocation();
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count_allocation();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAlloc = CountingAlloc;

#[test]
fn counter_detects_a_heap_allocation() {
    start_tracking();
    let boxed = Box::new(1_u32);
    let allocated = stop_tracking();
    assert!(allocated > 0);
    drop(boxed);
}

const SPAN: [i64; 2] = [0, 1_000_000_000];

fn state() -> NavigationState {
    NavigationState {
        pose: Se3::identity(),
        velocity: Vec3::zeros(),
        gyro_bias: Vec3::zeros(),
        accel_bias: Vec3::zeros(),
    }
}

fn samples() -> [MotionSample; 3] {
    [SPAN[0], 500_000_000, SPAN[1]].map(|timestamp_ns| MotionSample {
        timestamp_ns,
        angular_velocity: Vec3::zeros(),
        acceleration: Vec3::from_rows([[0.0], [0.0], [-9.81]]),
    })
}

fn integrate() -> InertialFactor {
    InertialFactor::<f64>::from_samples(
        &samples(),
        Vec3::zeros(),
        Vec3::zeros(),
        ImuNoise::<f64>::diagonal([1.0; 6]).unwrap(),
        Matrix::identity(),
    )
    .unwrap()
}

#[test]
fn inertial_integration_produces_a_finite_residual() {
    let factor = integrate();
    let residual = factor
        .residual(&state(), &state(), SPAN, Vec3::zeros())
        .unwrap();
    assert!(residual.iter().all(|value| value.is_finite()));
}

const LOSS: RobustLoss = RobustLoss::Huber { scale: 100.0 };

fn inertial_equations(
    factor: &InertialFactor,
    host: &NavigationState,
    target: &NavigationState,
) -> NormalEquations<15> {
    let residual = |end: &NavigationState| factor.residual(host, end, SPAN, Vec3::zeros()).unwrap();
    let mut jacobian = [[0.0; 15]; 15];
    let step = 1e-5;
    for column in 0..15 {
        let [plus, minus] = [step, -step].map(|shift| {
            let mut changed = *target;
            let mut delta = [0.0; 15];
            delta[column] = shift;
            changed.apply_increment(&delta).unwrap();
            residual(&changed)
        });
        for (row, (a, b)) in jacobian.iter_mut().zip(plus.into_iter().zip(minus)) {
            row[column] = (a - b) / (2.0 * step);
        }
    }
    let mut equations = NormalEquations::default();
    equations
        .add_block(LOSS, &residual(target), &jacobian)
        .unwrap();
    equations
}

#[test]
fn inertial_equations_are_finite_at_the_identity_state() {
    let equations = inertial_equations(&integrate(), &state(), &state());
    assert!(equations.cost.is_finite());
    assert!(equations.gradient.iter().all(|value| value.is_finite()));
}

fn solve(window: &mut KeyframeWindow<2>, frames: [FrameHandle; 2]) {
    let factor = integrate();
    window
        .optimize_lm(
            &[frames[1]],
            LmOptions {
                max_trials: 2,
                ..LmOptions::default()
            },
            |window| {
                Ok(inertial_equations(
                    &factor,
                    window.get(frames[0]).unwrap(),
                    window.get(frames[1]).unwrap(),
                ))
            },
            |_| {},
        )
        .unwrap();
}

#[test]
fn two_frame_inertial_solve_keeps_both_residents() {
    let mut window = KeyframeWindow::<2>::new();
    let frames = [
        window.insert(state()).unwrap(),
        window.insert(state()).unwrap(),
    ];
    solve(&mut window, frames);
    assert_eq!(window.get(frames[0]), Ok(&state()));
    assert!(window.get(frames[1]).is_ok());
}

fn batch() -> NormalEquations<30> {
    let mut batch = NormalEquations::<30> {
        cost: 7.0,
        ..Default::default()
    };
    for (i, row) in batch.hessian.iter_mut().enumerate() {
        row[i] = 4.0;
        row[(i + 15) % 30] = 1.5;
        batch.gradient[i] = (i as f64 - 9.0) / 13.0;
    }
    batch
}

fn marginalize(window: &mut KeyframeWindow<2>, frames: [FrameHandle; 2]) -> DensePrior<15, 1> {
    window
        .marginalize_frame::<30, 15, 1>(&frames, frames[0], &batch())
        .unwrap()
}

#[test]
fn marginalizing_one_frame_leaves_the_retained_resident() {
    let mut window = KeyframeWindow::<2>::new();
    let frames = [
        window.insert(state()).unwrap(),
        window.insert(state()).unwrap(),
    ];
    let prior = marginalize(&mut window, frames);
    assert!(prior.cost(&window).unwrap().is_finite());
    assert_eq!(window.get(frames[1]), Ok(&state()));
    assert!(window.get(frames[0]).is_err());
}

fn cycle(window: &mut KeyframeWindow<2>, live: &mut [FrameHandle; 2]) {
    let factor = integrate();
    black_box(
        factor
            .residual(
                window.get(live[0]).unwrap(),
                window.get(live[1]).unwrap(),
                SPAN,
                Vec3::zeros(),
            )
            .unwrap(),
    );
    solve(window, *live);
    black_box(marginalize(window, *live).cost(window).unwrap());
    live[0] = live[1];
    live[1] = window.insert(state()).unwrap();
}

#[test]
fn two_solver_cycles_restore_a_full_window() {
    let mut window = KeyframeWindow::<2>::new();
    let mut live = [
        window.insert(state()).unwrap(),
        window.insert(state()).unwrap(),
    ];
    cycle(&mut window, &mut live);
    cycle(&mut window, &mut live);
    assert!(window.get(live[0]).is_ok());
    assert!(window.get(live[1]).is_ok());
}

const WARM_UP: usize = 4;
const ITERATIONS: usize = 16;

#[test]
fn repeated_solver_cycles_allocate_nothing_after_workspace_creation() {
    let mut window = KeyframeWindow::<2>::new();
    let mut live = [
        window.insert(state()).unwrap(),
        window.insert(state()).unwrap(),
    ];
    for _ in 0..WARM_UP {
        cycle(&mut window, &mut live);
    }
    start_tracking();
    for _ in 0..ITERATIONS {
        cycle(&mut window, &mut live);
    }
    let allocated = stop_tracking();
    let compiler = Command::new("rustc")
        .arg("--version")
        .output()
        .expect("query rustc version");
    eprintln!(
        "Target: {}-{}; compiler: {}; workload: 3-sample inertial integration, \
         15-DoF LM solve and one-frame marginalization; warm-up: {WARM_UP}; \
         samples: {ITERATIONS}; allocations: {allocated}",
        consts::ARCH,
        consts::OS,
        String::from_utf8_lossy(&compiler.stdout).trim()
    );
    assert_eq!(allocated, 0);
    assert!(window.get(live[0]).is_ok());
    assert!(window.get(live[1]).is_ok());
}

#[test]
fn full_window_returns_an_explicit_capacity_error() {
    let mut window = KeyframeWindow::<2>::new();
    let first = window.insert(state()).unwrap();
    let second = window.insert(state()).unwrap();
    start_tracking();
    let overflow = window.insert(state());
    let allocated = stop_tracking();
    assert_eq!(overflow, Err(WindowError::Full));
    assert_eq!(allocated, 0);
    assert_eq!(window.get(first), Ok(&state()));
    assert_eq!(window.get(second), Ok(&state()));
    assert_eq!(
        KeyframeWindow::<0>::new().insert(state()),
        Err(WindowError::Full)
    );
}
