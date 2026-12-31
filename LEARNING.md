# Learn this project from zero

## 1. Python and NumPy used here
- An **array** is a grid of numbers. `shape (20000, 253)` means 20,000 paths of 253 prices.
- **Vectorised** code (`a * b`) works on whole arrays at once, so no slow loops.
- `axis=0` works down the rows (across paths); `axis=1` along the columns (across days).
- `X @ W` is matrix multiplication.
- A **seed** makes random numbers repeatable, so you can debug.

## 2. Finance and statistics
- **Return**: the change in price. **Log return**: `r = ln(P_t / P_{t-1})`. Log returns add over time.
- **Mean**: the average. **Standard deviation**: the typical distance from the average.
- **Volatility (sigma)**: standard deviation of returns, scaled to a year by `sqrt(252)`,
  because variances of independent days add.
- **Drift (mu)**: the expected yearly growth rate.
- **Normal distribution**: the bell curve. **Fat tails**: extreme days happen more often than it predicts.

## 3. The model: geometric Brownian motion
`dS = mu*S*dt + sigma*S*dW` means: change = steady growth + random shock, both
proportional to the price. Applying Ito's lemma to `ln S` gives

`S_t = S_0 * exp((mu - sigma^2/2)t + sigma*W_t)`

The `-sigma^2/2` appears because `exp` of random noise averages above 1.
Example: +20% then -20% gives 0.96, not 1.00.

## 4. Monte Carlo
Generate many random futures and measure the results. The error shrinks like
`1/sqrt(paths)`: 100 times more paths gives about 10 times more accuracy.
More paths cannot fix a wrong model or bad inputs.

## 5. sim.py, function by function
| Function | What it does |
|---|---|
| `load_prices` | reads the Close column and rejects bad data |
| `log_returns` | prices to daily log returns |
| `estimate` | returns to yearly mu and sigma |
| `simulate_gbm` | random normal shocks, one per path per day |
| `simulate_bootstrap` | glues together random 5-day blocks of real returns |
| `_to_prices` | cumulative sum, then `exp`, starting at today's price |
| `risk` | VaR (95th percentile loss) and CVaR (average loss beyond it) |
| `demo_prices` | synthetic fat-tailed data |
| `plot` | sample paths, median and 5-95% band |

## 6. Neural networks (nn.py)
The simulator itself uses **no neural network**. `nn.py` is an added experiment.

**A neuron** multiplies each input by a weight, adds a bias, then applies an
**activation**. Here that is `tanh`, which squashes to -1..1. Without it, stacked
layers would collapse into one straight-line model.

**Our network**: 10 inputs -> 16 hidden neurons -> 1 output.
Parameters: 10*16 + 16 + 16*1 + 1 = **193**.

**Forward pass**: `h = tanh(X W1 + b1)`, `prediction = h W2 + b2`.

**Loss**: mean squared error, `mean((prediction - truth)^2)`.

**Backpropagation** is the chain rule, applied from the loss backwards:
1. `d_out = 2(prediction - truth)/n`
2. `grad W2 = h^T d_out`
3. `d_h = (d_out W2^T) * (1 - h^2)`
4. `grad W1 = X^T d_h`

**Gradient descent**: `w = w - learning_rate * gradient`. A **batch** is 32 examples
per step; an **epoch** is one pass over all training data.

**Overfitting**: memorising noise. Watch for train error well below test error.

**Rules that keep it honest**: split by time, compute scaling from training data only,
and compare with a simple baseline. Daily returns are close to unpredictable, so do
not expect to beat the baseline by much, if at all.

The gradient test nudges each weight and checks that the loss changes as backprop says.

## 7. Other network families (later projects)
- **CNN**: slides small filters over images. Used by YOLO (football tracking).
- **Attention / transformers**: each item weighs the others. Used in AlphaFold.
- **RNN / LSTM**: carries a memory along a sequence. One option for demand forecasting.

## 8. Exercises
1. Change the hidden size to 2, then 128. Compare train and test error.
2. Set `lr` to 1.0 and watch what happens.
3. Set `--paths 100` and run with different seeds. How much does VaR move?
4. Replace `tanh` with ReLU, update `backward`, and keep the gradient test passing.
