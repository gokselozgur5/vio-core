#ifndef VIO_H
#define VIO_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VioEstimator VioEstimator;
typedef int32_t VioStatus;
enum {
    VIO_OK = 0,
    VIO_NULL_POINTER = 1,
    VIO_MISALIGNED_POINTER = 2,
    VIO_NON_FINITE_INPUT = 3,
    VIO_INVALID_PARAMETER = 4,
    VIO_PANIC = 5
};

typedef struct {
    double rotation[3][3]; /* Row-major body-to-world proper rotation. */
    double position[3];    /* Body origin in world coordinates, meters. */
    double velocity[3];    /* World-frame velocity, meters per second. */
    double gyro_bias[3];   /* Body-frame angular rate bias, radians per second. */
    double accel_bias[3];  /* Body-frame acceleration bias, meters per second squared. */
} VioInitOptions;

/* Serialize all calls on a handle. Aligned, non-null handles must be live.
 * Create writes one owning pointer on success. Output storage must be writable
 * and exclusive for the call. Release that handle exactly once with destroy. */
VioStatus vio_estimator_create(VioEstimator **out);

/* Options must be readable and immutable during the call and disjoint from the
 * handle allocation. Success replaces the initial frame. Failure preserves it. */
VioStatus vio_estimator_initialize(VioEstimator *handle, const VioInitOptions *options);

/* Clear the initial frame. Valid even when the estimator is already empty. */
VioStatus vio_estimator_reset(VioEstimator *handle);

/* Consume the handle, including when destruction returns VIO_PANIC. */
VioStatus vio_estimator_destroy(VioEstimator *handle);

#ifdef __cplusplus
}
#endif

#endif
