# Neural network basics

## The network itself

A neural network is loosely inspired by the brain: layers of "neurons" that
process data, pick up patterns and make decisions. It has an **input layer**,
some **hidden layers**, and an **output layer**.

The output is just raw numbers (logits), so you turn it into a decision:
- **argmax:** pick the biggest one (hard 0 or 1)
- **softmax:** squash everything into probabilities between 0 and 1 that sum to 1

Softmax is the useful one for training, because it's smooth, so you can
backpropagate through it to tune the weights and biases.

**Hidden layers** apply an **activation function**. The ones we saw were
**ReLU, sigmoid and softplus**. By scaling and shifting these with weights and
biases and adding them up, the network can bend a curve to fit pretty much any
set of data points. That's really all a neural net is doing.

## Training: forward and backward

1. **Forward propagation:** push the input through and get a prediction.
2. **Loss function:** compare the prediction with the real answer to get the error.
3. **Backpropagation:** send the error backwards. Using the **chain rule**,
   work out how much each weight contributed to the mistake (its gradient).
4. **Gradient descent:** nudge every weight slightly in the direction that
   lowers the error. Repeat.

## Entropy and cross-entropy

- **Entropy:** how uncertain or random a distribution is. Higher entropy means
  less predictable.
- **Cross-entropy:** how different the model's predicted distribution is from
  the true one. It's *the* loss for classification (and for LLMs, where
  "classification" is just "which token comes next"). Lower means the
  predictions are closer to the truth.

## CNNs (for images)

A **Convolutional Neural Network** learns features like edges, shapes and
textures straight from pixels, so there's no hand-made feature extraction.

- **Convolution layer:** small filters slide over the image, each detecting a
  particular pixel pattern.
- **ReLU:** cleans up the filter output by zeroing negatives.
- **Pooling:** shrinks the image (e.g. 4×4 → 2×2, keeping the max of each
  region), which cuts compute.
- **Fully connected layer:** looks at the reduced features and decides the class.

**IMPORTANT:** because each filter looks at a *region* of pixels, not one pixel,
CNNs capture how nearby pixels relate (spatial correlations) and can tolerate
small shifts in the image.

## RNNs (for sequences)

A **Recurrent Neural Network** handles sequences (text, speech, time series)
step by step. The output/hidden state from one step is fed back in at the next,
which gives it memory of what came before. It's used for translation, speech
recognition, text generation and sentiment.

Key features: it processes one step at a time, it keeps a hidden state, and it
**shares the same weights across all time steps**.

**IMPORTANT (this is the bit that stuck with me):** no matter how many times
you unroll the RNN, it's the *same* weight carrying old information forward,
so that weight gets multiplied in again and again:

- **Vanishing gradient (W < 1):** old inputs shrink towards nothing, so the far
  past has no say in the output.
- **Exploding gradient (W > 1):** old inputs blow up into huge numbers and drown
  out the current input.

Either way training goes bad. You either crawl (tiny steps) or bounce around
(huge steps), and the loss never settles at a good value. **LSTMs and GRUs**
were made to fix this, and later Transformers sidestepped it entirely
([next note](02-transformers-first-pass.md)).
