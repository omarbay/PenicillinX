# penicillin-gym
is a high-performance, differentiable implementation of the industry-standard Industrial Penicillin Simulation (IndPenSim) benchmark, re-engineered entirely in JAX


Unlike the original MATLAB/NumPy versions, this package transforms the bioreactor simulation into a differentiable physics engine. It enables gradient-based optimization through the biological dynamics (dx/dt) and supports massive vectorization, allowing researchers to run thousands of parallel fermentation batches on a single GPU.
