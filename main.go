package main

import (
	"fmt"

	"github.com/mehrfarhadi/numerical_algebra/vector"
)

func main() {
	N := 1024
	A := make([]float32, N)
	B := make([]float32, N)

	// Initialize A and B
	for i := 0; i < N; i++ {
		A[i] = 1.0
		B[i] = 2.0
	}

	result, err := vector.DotProduct(A, B)
	if err != nil {
		fmt.Println(err)
	}
	fmt.Println(result)
}
