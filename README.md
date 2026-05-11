# Pytorch exercises

*AI assistance status*: Used LLMs to answer some questions on the tutorial or parameters, find some bugs, as well as for some optimizations later. Code is all written by hand.

My run through the quickstart tutorial, and a few quick attempts to improve over the dumb baseline of a basic MLP with SGD
I tried

- MLP optimized with SGD
- MLP (same architecture) optimized with AdamW
- Convolutional NN (4 runs: basic, with hyperparameter tuning, with BatchNorm, with dropout)

# Results summary

With MLPs (without optimizing architecture) I managed to get around 85% test accuracy on fashion MNIST, which seems decent given 83.5% human performance and some of the posted results on the [GitHub](https://github.com/zalandoresearch/fashion-mnist) being in a similar range.
The main difference between SGD and AdamW was that with SGD I needed to tweak and experiment with the learning rate to reach this accuracy, whereas AdamW was significantly easier in that respect and found a good learning rate/momentum by itself. (Followup: Read "Why Momentum works")

ConvNet: Initially I was dismayed, despite changing the architecture significantly (to something very similar to LeNet with which LeCun solved the original MNIST) I basically got the same accuracy overall, capping out just below 86.5% - which was about the max I could get with a simple MLP.
However, this is part of ML life, so I applied a bunch of tweaks, throwing a bit more compute at the problem (lowering learning rate since AdamW has momentum, increasing the number of epochs, increasing the capacity of the network) I managed to max out at 89.8% accuracy, just below 90%.
More compute might sound like cheating, but the previous tries would not scale with more compute via epochs (maybe slightly by making the network larger).
I then tried batch normalization, which got me to 90.6% accuracy, albeit with a longer training run (5m13s).
With batch normalization + dropout in the classification layer I got to 92.4% accuracy, but my training time exploded to 15m13s (Note that I am currently running this all on a fairly old ultra-low voltage laptop CPU. I can't wait to be back home and run all this on a more recent desktop
with a proper GPU, also to compare CUDA vs CPU).

I really wanted to get at least near 95% accuracy (which is fairly hard, SOTA on FashionMNIST is around 96.9%), so I added several more optimizations:
- A learning rate schedule using cosine annealing (essentially, use a cosine function to gradually lower the learning rate later during the run, the idea being that smaller updates are necessary by then)
- Some hyperparameter tuning for AdamW (lower weight decay)
- Data augmentation: Add random cropping and horizontal flips on the training dataset to further improve generalisation of the network

With all of this, I at least got to 93.1% accuracy with a training time of 17m 26s (includes evaluation after each epoch).
