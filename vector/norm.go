package vector

import "math"

func Norm(a []float32) float32 {
	total := float32(0)
	for _, num := range a {
		total += num * num
	}
	return float32(math.Sqrt(float64(total)))
}
