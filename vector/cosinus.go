package vector

func Cosinus(a []float32, b []float32) (float32, error) {
	product, err := DotProduct(a, b)
	if err != nil {
		return 0, err
	}
	norma := Norm(a)
	normb := Norm(b)

	return product / (normb * norma), nil
}
