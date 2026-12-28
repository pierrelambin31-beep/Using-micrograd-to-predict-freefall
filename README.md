# Using micrograd to predict free fall

This project recovers the initial height, initial velocity and gravitational acceleration of a thrown ball from noisy position data. The fit uses gradient descent, with gradients computed by [micrograd](https://github.com/karpathy/micrograd), Andrej Karpathy's small scalar autograd engine.

A second notebook fits the same kind of data with a small neural network that knows nothing about the physics, to compare the two approaches. The network follows the path inside the time range it was trained on, but fails to predict the rest of the fall.

## Physical model

### Method

The ball follows the free-fall equation, without air resistance:

```
y(t) = h0 + v0·t − ½·g·t²
```

The notebook [throw_ball.ipynb](throw_ball.ipynb):

1. Computes the exact path at 20 evenly spaced times between 0 s and 1 s.
2. Adds Gaussian noise with a standard deviation of 0.1 m.
3. Starts `h0`, `v0` and `g` at random values between 0 and 10, stored as micrograd `Value` objects.
4. Minimises the sum of squared errors by gradient descent (2000 steps, step size 0.025).

This is a fit of three physical parameters, not a neural network.

### Results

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

## Neural network

### Method

The notebook [throw_ball_MLP.ipynb](throw_ball_MLP.ipynb):

1. Computes the exact path at 20 evenly spaced times between 0 s and 1.5 s, and adds the same level of noise (0.1 m).
2. Builds a multilayer perceptron (MLP) with one input (time), two hidden layers of 8 `tanh` neurons and one linear output (height), for a total of 97 parameters.
3. Minimises the sum of squared errors by gradient descent (1000 steps, step size 0.0025).
4. Evaluates the trained network up to 2.5 s, beyond the training data.

### Results

![Network prediction, noisy data and exact path](assets/mlp_extrapolation.png)

*Height (m) against time (s): network in blue, noisy training data in orange, exact path in green. The equation is continued below y = 0, ignoring the ground.*

- **Between 0 s and 1.5 s, the network follows the data.** The final loss is 0.238 m² over 20 points, a root-mean-square error of about 0.11 m, close to the 0.1 m noise level.
- **After 1.5 s, the prediction is wrong.** At 1.8 s, when the ball reaches the ground, the network still predicts a height of 1.84 m. It then levels off, at 1.39 m for 2.5 s.

The network is a combination of `tanh` functions, which flatten out away from the training data. Nothing in the loss tells it that the acceleration is constant. The physical model has that knowledge built into its equation, with 3 parameters instead of 97.

As in the first notebook, no seed is set, so results change between runs.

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

Open `throw_ball.ipynb` or `throw_ball_MLP.ipynb` in VS Code or another notebook editor, select the `.venv` kernel and run all cells.

## Files

| File | Contents |
|---|---|
| `throw_ball.ipynb` | Fit of the physical model |
| `throw_ball_MLP.ipynb` | Fit of the neural network and extrapolation test |
| `engine.py` | micrograd's `Value` class: scalar values with automatic differentiation |
| `nn.py` | micrograd's neural network classes |
| `requirements.txt` | Python dependencies |

## Credits

`engine.py` and `nn.py` come from [karpathy/micrograd](https://github.com/karpathy/micrograd); the changes are an import path in `nn.py`, a `tanh` operation added to `Value`, and `tanh` instead of ReLU as the activation of `Neuron`. They are distributed under the MIT License, reproduced in [LICENSE-micrograd](LICENSE-micrograd).
