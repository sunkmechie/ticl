RoboGAM: The Interpretable Physics Foundation Model for Robotics

RoboGAM is a high-performance, JAX-native evolution of the Microsoft GAMformer architecture. It is designed to learn interpretable physics "shape functions" from massive spatiotemporal datasets, providing a "Glassbox" alternative to black-box robotics transformers.
The Vision: Beyond Black-Box Robotics

Current foundation models for robotics (VLAs) are notoriously difficult to interpret. When a robot fails, it’s hard to know why. RoboGAM leverages Generalized Additive Models (GAMs) to ensure that every decision—from torque control to path planning—is tied to identifiable physics components (e.g., gravity, friction, fluid dynamics).
Technical Objectives

    JAX Surgery: Porting the additive attention mechanism from PyTorch to JAX/Equinox for TPU-native performance.

    Physics-First Pre-training: Utilizing "The Well" (15TB) from Polymathic AI—the world's largest archive of spatiotemporal physics simulations.

    Zero-Shot Generalization: Evaluating the model's ability to "solve" physical dynamics it has never seen before by leveraging in-context learning.

Repository Structure

    /robogam_jax:  Active development of the JAX engine, including the Equinox model and Grain data loaders.

    /original_ticl: Legacy PyTorch implementation of the TICL (Tabular In-Context Learning) suite, preserved for benchmarking and attribution.

Roadmap

    [ ] Phase 1: JAX implementation of Additive Attention & Initial Test Shards.

    [ ] Phase 2: Large-scale training on TPU clusters.

    [ ] Phase 3: Integration with Embodied AI simulators and weights release.

Attribution

This project is a derivative of the Microsoft TICL repository (Apache 2.0).

    Original Authors: Noah Hollmann, Samuel Müller, Katharina Eggensperger, Frank Hutter, Andreas Mueller.

    Derivative Work: Optimized for spatiotemporal physics and high-throughput JAX/TPU training.
