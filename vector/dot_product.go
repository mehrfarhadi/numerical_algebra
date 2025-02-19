package vector

/*
#cgo LDFLAGS: -L. -ldotproduct
#include <stdlib.h>

float launchDotProduct(float *A, float *B, int N);
*/
import "C"
import (
	"errors"
	"unsafe"
)

func DotProduct(a []float32, b []float32) (float32, error) {
	if len(a) != len(b) {
		return 0.0, errors.New("size of two array not equal")
	}

	// Call the CUDA function
	result := C.launchDotProduct(
		(*C.float)(unsafe.Pointer(&a[0])),
		(*C.float)(unsafe.Pointer(&b[0])),
		C.int(len(a)),
	)
	return float32(result), nil
}

func IsUnitVector(a []float32, b []float32) (bool, error) {
	if len(a) != len(b) {
		return false, errors.New("size of two array not equal")
	}

	// Call the CUDA function
	result := C.launchDotProduct(
		(*C.float)(unsafe.Pointer(&a[0])),
		(*C.float)(unsafe.Pointer(&b[0])),
		C.int(len(a)),
	)

	if float32(result) != 1 {
		return false, nil
	}

	return true, nil
}

func IsOrthogonal(a []float32, b []float32) (bool, error) {
	if len(a) != len(b) {
		return false, errors.New("size of two array not equal!")
	}

	// Call the CUDA function
	result := C.launchDotProduct(
		(*C.float)(unsafe.Pointer(&a[0])),
		(*C.float)(unsafe.Pointer(&b[0])),
		C.int(len(a)),
	)

	if float32(result) != 0 {
		return false, nil
	}

	return true, nil
}
