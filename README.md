# PSLabHub

**PSLabHub** is a work-in-progress software suite for distributed computing between a PC and a PlayStation 3 system running HEN/HAN/CFW.  
The project is currently under active development and **does not yet have stable or production-ready functionality**.

Its main goal is to explore cluster-style computation on PS3 hardware and to demonstrate distributed processing through a Java-based PC client and a PS3-side server application.  
The current demo focus is neural network training, starting with a multilayer perceptron workflow.

---

## Project Status

> **Status:** In development  
> **Stability:** Experimental / unstable  
> **Production readiness:** Not ready

This repository is evolving rapidly.  
APIs, message formats, application layout, and internal data structures may change without notice.

---

## Overview

PSLabHub is designed as a two-part system:

- **PC Client** — a Java console application used to start, configure, and communicate with the PS3-side server.
- **PS3 Server** — a menu-driven application that receives tasks, executes computations, and returns results over the local network.

The project is intended to:
- synchronize PC and PS3 over LAN;
- send model data and parameters to the PS3;
- run distributed computations on the PS3;
- serialize trained models back to a file;
- transfer results back to the PC.

---

## Main Features

- Main menu for launching applications.
- Application loader from the main menu.
- Console text output.
- Graphical oscilloscope-style debug view for static data rendering.
- Model serialization and deserialization.
- Socket-based PC ↔ PS3 communication.
- Preliminary SPU-related workflow and synchronization experiments.
- Perceptron model design and training concept.

---

## Current Goals

The project is currently focused on:

- batching input data;
- distributing workload across SPU cores;
- coordinating PPE/SPU execution;
- implementing the actual learning mechanism on SPU;
- aggregating and averaging gradients on PPE;
- completing the first stable end-to-end training pipeline.

---

## Architecture

### PC Side
The PC side is a Java console application.  
It accepts command-line arguments and acts as the control client for the PS3 server.

### PS3 Side
The PS3 side contains:
- a main menu;
- task launch logic;
- computation modules;
- internal data transfer structures;
- communication handlers for network exchange.

### Data Flow
1. PC sends model parameters and training data to PS3.
2. PS3 initializes the model and prepares the workload.
3. SPU units perform the requested computation.
4. Results are aggregated on PPE.
5. The trained model is serialized.
6. The final model file is sent back to PC.

---

## Debug and Visualization Tools

The project includes a lightweight graphing/oscilloscope tool intended for debugging and monitoring values such as:
- training loss;
- load;
- throughput;
- FLOPS;
- other runtime metrics.

This tool is still being refined and may change as the project evolves.

---

## Updates and Changes

This section is reserved for ongoing development notes and future changelog entries.

### 2026-06-04
- Initial project README created.
- Added work-in-progress status.
- Documented current architecture and goals.

### Planned
- SPU training loop implementation.
- Batch distribution and scheduler logic.
- Gradient averaging on PPE.
- More stable PC ↔ PS3 protocol.
- Expanded debug metrics and graph output.

---

## Tech Stack

- **PC client:** Java
- **PS3 side:** PSL1GHT / native PS3 homebrew environment
- **Communication:** TCP/UDP socket communication over local network
- **Target hardware:** PlayStation 3 with HEN/HAN/CFW

---

## Important Note

This project is experimental.  
Many components are present in prototype form only, and the system is not yet stable enough for general use.

---

## License

License information will be added later.

---

## Author

Project maintained by the author of PSLabHub.  
Further contact and contribution details will be added as the project matures.
