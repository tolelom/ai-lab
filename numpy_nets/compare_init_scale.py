import numpy as np

from mnist.loader import load_image_batch
from numpy_nets.deep_cnn import (
    DeepCNN,
    deep_accuracy,
    deep_backward,
    deep_forward,
    init_deep_cnn,
    parameters,
)
from numpy_nets.dense import cross_entropy, one_hot
from numpy_nets.optimizers import SGD

SCALES = [0.01, 0.1, 1.0, 10.0, 100.0]
TRAIN_SIZE = 6000
TEST_SIZE = 2000
EPOCHS = 5
BATCH = 100


def scaled_model(scale: float, batchnorm: bool) -> DeepCNN:
    model = init_deep_cnn([1, 8, 16], 28, 10, seed=0, batchnorm=batchnorm)
    for conv in model.convs:
        conv.kernels[:] *= scale
    return model


def train(
    model: DeepCNN, x: np.ndarray, labels: np.ndarray
) -> list[float]:
    optimizer = SGD(0.1)
    targets = one_hot(labels, 10)
    rng = np.random.default_rng(0)
    history = []
    for _ in range(EPOCHS):
        order = rng.permutation(len(x))
        losses = []
        for start in range(0, len(x), BATCH):
            batch = order[start:start + BATCH]
            probs, cache = deep_forward(x[batch], model, training=True)
            losses.append(cross_entropy(probs, targets[batch]))
            grads = deep_backward(probs, targets[batch], cache, model)
            optimizer.step(parameters(model), parameters(grads))
        history.append(float(np.mean(losses)))
    return history


def main() -> None:
    x_train, y_train = load_image_batch("train")
    x_test, y_test = load_image_batch("test")
    x_train, y_train = x_train[:TRAIN_SIZE], y_train[:TRAIN_SIZE]
    x_test, y_test = x_test[:TEST_SIZE], y_test[:TEST_SIZE]
    print(f"MNIST {TRAIN_SIZE} train / {TEST_SIZE} test, CNN 1-8-16, "
          f"SGD lr=0.1, conv init x scale")
    header = " ".join(f"ep{e:<5}" for e in range(1, EPOCHS + 1))
    print(f"{'scale':>6} {'BN':>3} {'block2 std':>10} {'init loss':>9} "
          f"{header} {'test':>6}")
    for scale in SCALES:
        for batchnorm in (False, True):
            model = scaled_model(scale, batchnorm)
            with np.errstate(all="ignore"):
                probs, cache = deep_forward(
                    x_train[:BATCH], model, training=True
                )
                block2_std = cache.blocks[1].pre_relu.std()
                init_loss = cross_entropy(probs, one_hot(y_train[:BATCH], 10))
                history = train(model, x_train, y_train)
                accuracy = deep_accuracy(x_test, y_test, model)
            losses = " ".join(f"{loss:<7.4f}" for loss in history)
            mark = "on" if batchnorm else "-"
            print(f"{scale:>6} {mark:>3} {block2_std:>10.3g} "
                  f"{init_loss:>9.3f} {losses} {accuracy:>6.4f}", flush=True)


if __name__ == "__main__":
    main()
