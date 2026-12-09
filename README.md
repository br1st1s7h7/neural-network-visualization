# Inside a Neural Network
### Visualizing Forward Propagation with Python Turtle & NumPy

An animated, mathematically driven visualization of how information travels through a fully connected neural network — from input features to output probabilities.

This project combines deep learning mathematics with creative programming to make neural network mechanics visually intuitive.

## Demo

![Neural Network Animation](S1.gif)

## Screenshot

![Neural Network Visualization](photo.png)

## Features

- Seven-layer fully connected neural network
- Actual mathematical forward propagation
- Dynamic neuron activation values
- Animated weighted signal propagation
- Glowing neurons and curved connections
- Signal-strength-based color blending
- ReLU activation in hidden layers
- Softmax output probabilities
- Automatic predicted class highlighting
- Continuous simulation with randomized inputs

## Neural Network Architecture

```text
Input Layer    :  8 neurons
Hidden Layer 1 : 12 neurons
Hidden Layer 2 : 16 neurons
Hidden Layer 3 : 16 neurons
Hidden Layer 4 : 12 neurons
Hidden Layer 5 :  8 neurons
Output Layer   :  4 neurons
```

| Specification | Value |
|---|---|
| Total layers | 7 |
| Hidden layers | 5 |
| Total neurons | 76 |
| Weighted connections | 864 |
| Biases | 68 |
| Total parameters | 932 |
| Hidden activation | ReLU |
| Output activation | Softmax |

## Mathematical Implementation

### Forward Propagation

Each layer computes a weighted sum of its inputs and adds a bias.

```math
z^{(l)} = a^{(l-1)}W^{(l)} + b^{(l)}
```

### ReLU Activation

```math
ReLU(z) = \max(0,z)
```

### Softmax Activation

```math
P_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
```

### Signal Strength

The animated signal intensity is influenced by the absolute magnitude of the weighted contribution.

```math
S_{ij} = |a_i W_{ij}|
```

Stronger contributions receive greater visual emphasis.

## Technologies Used

- Python
- NumPy
- Turtle Graphics
- Tkinter
- Neural Network Mathematics

No TensorFlow or PyTorch is required.

## Installation

Clone the repository:

```bash
git clone https://github.com/br1st1s7h7/neural-network-visualization.git
cd neural-network-visualization
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the visualization:

```bash
python animation.py
```

On Windows, you can also use:

```bash
py animation.py
```

## Project Structure

```text
neural-network-visualization/
├── animation.py
├── requirements.txt
├── README.md
├── .gitignore
├── LICENSE
└── assets/
    ├── demo.gif
    └── screenshot.png
```

## How It Works

1. Generate randomized numerical input features.
2. Compute forward propagation using weights and biases.
3. Apply ReLU activation across hidden layers.
4. Calculate weighted signal contributions.
5. Animate information flow between consecutive layers.
6. Calculate output probabilities using Softmax.
7. Highlight the class with the highest probability.
8. Reset and repeat with new input features.

## Limitations

This project is an educational visualization rather than a trained classification model.

The weights and biases are randomly initialized. The displayed Softmax probabilities do not represent validated prediction accuracy or calibrated confidence.

Animated particles represent mathematical contributions rather than physical signals.

## Future Improvements

- Interactive input configuration
- Customizable network architecture
- Adjustable animation speed
- Backpropagation visualization
- Gradient descent visualization
- Support for trained neural network weights
- Comparison of different activation functions

## Author

**Bristi Saha**

Data Science Student | Machine Learning & Artificial Intelligence Enthusiast

[GitHub](https://github.com/br1st1s7h7)

## License

This project is released under the MIT License.
