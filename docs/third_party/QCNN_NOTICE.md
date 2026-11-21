# QCNN architecture attribution

`fashion_models.py` implements the SU(4) circuit 9b and 44-parameter classical
CNN architecture described by Tak Hur, Leeseok Kim and Daniel K. Park in
*Quantum convolutional neural network for classical data classification*,
Quantum Machine Intelligence 4, 3 (2022), https://arxiv.org/abs/2108.00661.

The authors' implementation is https://github.com/takh04/QCNN, inspected at
commit `9091189e198cb9d50c5e938b224a17bcfb2c14f9`. Its Apache-2.0 license is
retained in `QCNN_LICENSE.txt`; `fashion_models.py` is provided under that license.
Other project files retain the repository license unless indicated otherwise.

QHorizon contributors rewrote the implementation for the installed PennyLane
version, added batched angle encoding, decomposed U3 gates into equivalent
primitive rotations, implemented the classical network with Autograd instead
of PyTorch, and retained optimizer state across updates. No external repository
training code is executed by this project.
