//! A small multilayer perceptron with tanh between layers: forward and backward passes on
//! whole batches.
//!
//! All the weights of a network live in one flat vector, so the optimiser and the gradient
//! clipping see a plain list of numbers. Each layer keeps them as PyTorch does: one row per
//! output.

use kart_core::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Layer {
    inputs: usize,
    outputs: usize,
    /// Where its weights start; the biases follow them.
    start: usize,
}

impl Layer {
    fn weights<'a>(&self, params: &'a [f32]) -> &'a [f32] {
        &params[self.start..self.start + self.inputs * self.outputs]
    }

    fn biases<'a>(&self, params: &'a [f32]) -> &'a [f32] {
        &params[self.start + self.inputs * self.outputs..self.end()]
    }

    fn end(&self) -> usize {
        self.start + (self.inputs + 1) * self.outputs
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Mlp {
    layers: Vec<Layer>,
    pub params: Vec<f32>,
}

/// The output of each layer for one batch, kept for the backward pass.
#[derive(Clone, Debug, Default)]
pub struct Activations {
    outputs: Vec<Vec<f32>>,
    /// Gradient of the loss with respect to the output of the layer being visited, and to its
    /// input.
    delta: Vec<f32>,
    below: Vec<f32>,
}

impl Activations {
    /// What the network answered: one row per sample.
    pub fn output(&self) -> &[f32] {
        self.outputs.last().map_or(&[], Vec::as_slice)
    }

    pub fn output_mut(&mut self) -> &mut [f32] {
        self.outputs.last_mut().map_or(&mut [], Vec::as_mut_slice)
    }
}

impl Mlp {
    /// A network of zeros. `sizes` goes from the inputs to the outputs.
    pub fn new(sizes: &[usize]) -> Self {
        assert!(sizes.len() >= 2, "a network needs inputs and outputs");
        let mut next = 0;
        let layers = sizes
            .windows(2)
            .map(|pair| {
                let layer = Layer {
                    inputs: pair[0],
                    outputs: pair[1],
                    start: next,
                };
                next = layer.end();
                layer
            })
            .collect();
        Self {
            layers,
            params: vec![0.0; next],
        }
    }

    pub fn inputs(&self) -> usize {
        self.layers[0].inputs
    }

    pub fn outputs(&self) -> usize {
        self.layers[self.layers.len() - 1].outputs
    }

    /// The weights (one row of `inputs` numbers per output) and biases of each layer.
    pub fn layers(&self) -> impl Iterator<Item = (usize, &[f32], &[f32])> {
        let params = &self.params;
        self.layers
            .iter()
            .map(|layer| (layer.inputs, layer.weights(params), layer.biases(params)))
    }

    /// Orthogonal weights scaled by `hidden_gain` (`last_gain` in the last layer), no biases.
    pub fn initialise(&mut self, rng: &mut Rng, hidden_gain: f64, last_gain: f64) {
        for (i, layer) in self.layers.iter().enumerate() {
            let last = i + 1 == self.layers.len();
            let gain = if last { last_gain } else { hidden_gain };
            let weights = orthogonal(layer.outputs, layer.inputs, rng);
            for (param, weight) in self.params[layer.start..].iter_mut().zip(weights) {
                *param = (gain * weight) as f32;
            }
        }
    }

    /// Answer a batch, one row per sample in `inputs` and in the result.
    pub fn forward<'a>(&self, inputs: &[f32], acts: &'a mut Activations) -> &'a [f32] {
        let params = &self.params;
        let rows = inputs.len() / self.inputs();
        acts.outputs.resize(self.layers.len(), Vec::new());
        for (i, layer) in self.layers.iter().enumerate() {
            let (before, after) = acts.outputs.split_at_mut(i);
            let input = before.last().map_or(inputs, Vec::as_slice);
            let output = &mut after[0];
            output.clear();
            output.resize(rows * layer.outputs, 0.0);
            product(
                Matrix::rows(input, layer.inputs),
                Matrix::columns(layer.weights(params), layer.inputs),
                output,
            );
            for row in output.chunks_exact_mut(layer.outputs) {
                for (y, bias) in row.iter_mut().zip(layer.biases(params)) {
                    *y += bias;
                }
            }
            if i + 1 < self.layers.len() {
                tanh(output);
            }
        }
        acts.output()
    }

    /// Add to `gradient` the gradient of a loss, given its derivative with respect to each
    /// output of the last `forward`, which had these same `inputs`.
    pub fn backward(
        &self,
        inputs: &[f32],
        acts: &mut Activations,
        loss_slope: &[f32],
        gradient: &mut [f32],
    ) {
        let Activations {
            outputs,
            delta,
            below,
        } = acts;
        delta.clear();
        delta.extend_from_slice(loss_slope);
        for (i, layer) in self.layers.iter().enumerate().rev() {
            let input = if i == 0 { inputs } else { &outputs[i - 1] };
            let (weights, biases) =
                gradient[layer.start..layer.end()].split_at_mut(layer.inputs * layer.outputs);
            product(
                Matrix::columns(delta, layer.outputs),
                Matrix::rows(input, layer.inputs),
                weights,
            );
            for row in delta.chunks_exact(layer.outputs) {
                for (g, d) in biases.iter_mut().zip(row) {
                    *g += d;
                }
            }
            if i > 0 {
                below.clear();
                below.resize(input.len(), 0.0);
                product(
                    Matrix::rows(delta, layer.outputs),
                    Matrix::rows(layer.weights(&self.params), layer.inputs),
                    below,
                );
                for (d, y) in below.iter_mut().zip(input) {
                    *d *= 1.0 - y * y; // the slope of tanh, from its value
                }
                std::mem::swap(delta, below);
            }
        }
    }
}

/// A dense matrix seen by rows, or transposed.
#[derive(Clone, Copy)]
struct Matrix<'a> {
    data: &'a [f32],
    rows: usize,
    columns: usize,
    row_step: usize,
    column_step: usize,
}

impl<'a> Matrix<'a> {
    /// `data` as it is stored, `width` numbers per row.
    fn rows(data: &'a [f32], width: usize) -> Self {
        Self {
            data,
            rows: data.len() / width,
            columns: width,
            row_step: width,
            column_step: 1,
        }
    }

    /// The transpose of `Matrix::rows(data, width)`.
    fn columns(data: &'a [f32], width: usize) -> Self {
        Self {
            data,
            rows: width,
            columns: data.len() / width,
            row_step: 1,
            column_step: width,
        }
    }
}

/// `out += a * b`, with `out` stored by rows.
fn product(a: Matrix, b: Matrix, out: &mut [f32]) {
    assert_eq!(a.columns, b.rows);
    assert_eq!(a.rows * a.columns, a.data.len());
    assert_eq!(b.rows * b.columns, b.data.len());
    assert_eq!(out.len(), a.rows * b.columns);
    // SAFETY: the asserts above say that each slice holds its whole matrix, and the steps are
    // those of `Matrix::rows` and `Matrix::columns`, which stay inside it. `out` is borrowed
    // mutably, so it does not overlap the others.
    unsafe {
        matrixmultiply::sgemm(
            a.rows,
            a.columns,
            b.columns,
            1.0,
            a.data.as_ptr(),
            a.row_step as isize,
            a.column_step as isize,
            b.data.as_ptr(),
            b.row_step as isize,
            b.column_step as isize,
            1.0,
            out.as_mut_ptr(),
            b.columns as isize,
            1,
        );
    }
}

/// Hyperbolic tangent of each value, to 4e-7: a quotient of polynomials fitted for this.
///
/// The compiler turns the loop into vector instructions, several times faster than calling
/// `f32::tanh`.
fn tanh(values: &mut [f32]) {
    const LIMIT: f32 = 7.9; // the result is 1 from here on
    const P: [f32; 6] = [
        1.0,
        1.373_052_3e-1,
        3.932_095e-3,
        2.931_926_5e-5,
        3.386_798_5e-8,
        -1.479_419e-11,
    ];
    const Q: [f32; 5] = [
        1.0,
        4.706_385_6e-1,
        2.747_828_9e-2,
        4.051_900_2e-4,
        1.380_606_1e-6,
    ];
    for value in values {
        let x = value.clamp(-LIMIT, LIMIT);
        let u = x * x;
        let p = P[0] + u * (P[1] + u * (P[2] + u * (P[3] + u * (P[4] + u * P[5]))));
        let q = Q[0] + u * (Q[1] + u * (Q[2] + u * (Q[3] + u * Q[4])));
        *value = x * p / q;
    }
}

/// A random matrix whose rows (or columns, if there are fewer) are perpendicular unit vectors.
fn orthogonal(rows: usize, columns: usize, rng: &mut Rng) -> Vec<f64> {
    let (count, length) = (rows.min(columns), rows.max(columns));
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(count);
    while basis.len() < count {
        let mut v: Vec<f64> = (0..length).map(|_| rng.normal()).collect();
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        for _ in 0..2 {
            // Twice: once is not exact to the last digits.
            for unit in &basis {
                let along = dot(&v, unit);
                v.iter_mut().zip(unit).for_each(|(x, u)| *x -= along * u);
            }
        }
        let norm = dot(&v, &v).sqrt();
        v.iter_mut().for_each(|x| *x /= norm);
        basis.push(v);
    }
    let at = |i: usize, j: usize| {
        if rows <= columns {
            basis[i][j]
        } else {
            basis[j][i]
        }
    };
    (0..rows * columns)
        .map(|k| at(k / columns, k % columns))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tanh_is_accurate_and_never_leaves_its_range() {
        let inputs: Vec<f32> = (-120_000..=120_000).map(|k| k as f32 * 1e-4).collect();
        let mut outputs = inputs.clone();
        tanh(&mut outputs);
        for (x, y) in inputs.iter().zip(&outputs) {
            assert!(
                (f64::from(*y) - f64::from(*x).tanh()).abs() < 4e-7,
                "tanh({x}) = {y}"
            );
            assert!(y.abs() <= 1.0);
        }
    }

    #[test]
    fn initial_weights_are_perpendicular() {
        for (rows, columns) in [(8, 3), (5, 5), (2, 9)] {
            let w = orthogonal(rows, columns, &mut Rng::new(1));
            let at = |i: usize, j: usize| {
                if rows <= columns {
                    w[i * columns + j]
                } else {
                    w[j * columns + i]
                }
            };
            let (count, length) = (rows.min(columns), rows.max(columns));
            for a in 0..count {
                for b in 0..count {
                    let dot: f64 = (0..length).map(|k| at(a, k) * at(b, k)).sum();
                    assert!((dot - f64::from(u8::from(a == b))).abs() < 1e-12);
                }
            }
        }
    }

    /// The gradient of `sum(slope * output)` against finite differences.
    #[test]
    fn the_gradient_is_the_slope_of_the_loss() {
        let mut mlp = Mlp::new(&[3, 5, 4, 2]);
        let mut rng = Rng::new(2);
        mlp.initialise(&mut rng, 1.4, 1.0);
        let mut random = |n: usize| (0..n).map(|_| rng.normal() as f32).collect::<Vec<f32>>();
        let (inputs, slope) = (random(7 * 3), random(7 * 2));
        let mut acts = Activations::default();
        let mut loss = |mlp: &Mlp| -> f64 {
            let outputs = mlp.forward(&inputs, &mut acts);
            let pairs = outputs.iter().zip(&slope);
            pairs.map(|(y, s)| f64::from(*y) * f64::from(*s)).sum()
        };
        let numeric: Vec<f64> = (0..mlp.params.len())
            .map(|k| {
                let mut moved = |by: f32| {
                    let mut other = mlp.clone();
                    other.params[k] += by;
                    loss(&other)
                };
                (moved(1e-2) - moved(-1e-2)) / 2e-2
            })
            .collect();
        loss(&mlp);
        let mut gradient = vec![0.0; mlp.params.len()];
        mlp.backward(&inputs, &mut acts, &slope, &mut gradient);
        for (k, (g, n)) in gradient.iter().zip(&numeric).enumerate() {
            assert!(
                (f64::from(*g) - n).abs() < 3e-3,
                "parameter {k}: {g} instead of {n}"
            );
        }
    }
}
