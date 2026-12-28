# Using micrograd to predict free fall

This project recovers the initial height, initial velocity and gravitational acceleration of a thrown ball from noisy position data. The fit uses gradient descent, with gradients computed by [micrograd](https://github.com/karpathy/micrograd), Andrej Karpathy's small scalar autograd engine.

## Method

The ball follows the free-fall equation, without air resistance:

```
y(t) = h0 + v0·t − ½·g·t²
```

The notebook [throw_ball.ipynb](throw_ball.ipynb):

1. Computes the exact path at 20 evenly spaced times between 0 s and 1 s.
2. Adds Gaussian noise with a standard deviation of 0.1 m.
3. Starts `h0`, `v0` and `g` at random values between 0 and 10, stored as micrograd `Value` objects.
4. Minimises the sum of squared errors by gradient descent (2000 steps, step size 0.025).

This is a fit of three physical parameters, not a neural network. The `MLP` class is available in `nn.py`, but the notebook does not use it.

## Results

Values from the run saved in the notebook, with a final loss of 0.143 m²:

| Parameter | True value | Estimate |
|---|---|---|
| `h0` | 1.5 m | 1.470 m |
| `v0` | 8 m/s | 7.963 m/s |
| `g` | 9.81 m/s² | 9.504 m/s² |

![Noisy path and fitted path](assets/fit.png)

*Height (m) against time (s): noisy data in blue, fitted path in orange.*

### Limitations

- **Results change between runs.** The noise and starting values are random and no seed is set. Other runs gave `g` between 8.87 and 10.02 m/s².
- **The fit has not fully converged.** After 2000 steps, `g` is 9.504 m/s² in the saved run, while the exact least-squares solution for the same data is 9.534 m/s².

## Getting started

The project was developed with Python 3.13.

```
git clone https://github.com/pierrelambin31-beep/Using-micrograd-to-predict-freefall.git
cd Using-micrograd-to-predict-freefall
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows, or `source .venv/bin/activate` on macOS and Linux. Then install the dependencies:

```
pip install -r requirements.txt
```

Open `throw_ball.ipynb` in VS Code or another notebook editor, select the `.venv` kernel and run all cells.

## Files

| File | Contents |
|---|---|
| `throw_ball.ipynb` | Data generation, model, optimisation and plots |
| `engine.py` | micrograd's `Value` class: scalar values with automatic differentiation |
| `nn.py` | micrograd's neural network classes |
| `requirements.txt` | Python dependencies |

## Credits

`engine.py` and `nn.py` come from [karpathy/micrograd](https://github.com/karpathy/micrograd); only an import path in `nn.py` was changed. They are distributed under the MIT License, reproduced in [LICENSE-micrograd](LICENSE-micrograd).
