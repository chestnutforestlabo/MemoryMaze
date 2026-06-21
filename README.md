# Memory-Maze: Scenario Driven Visual Language Navigation Benchmark for Guiding Blind People

This is the official repository for [Memory-Maze: Scenario Driven Visual Language Navigation Benchmark for Guiding Blind People](https://ieeexplore.ieee.org/document/11181068).

<p align="center">
    <img src="images/teaser.png" alt="Teaser Image" width="50%">
</p>

## Abstract
Visual Language Navigation (VLN) powered robots have the potential to guide blind people by understanding route instructions provided by sighted passersby. This capability allows robots to operate in environments often unknown a priori. Existing VLN models are insufficient for the scenario of navigation guidance for blind people, as they need to understand routes described from human memory, which frequently contains stutters, errors, and omissions of details, as opposed to those obtained by thinking out loud, such as in the R2R dataset. However, existing benchmarks do not contain instructions obtained from human memory in natural environments. To this end, we present our benchmark, Memory-Maze, which simulates the scenario of seeking route instructions for guiding blind people. Our benchmark contains a maze-like structured virtual environment and novel route instruction data from human memory. Our analysis demonstrates that instruction data collected from memory was longer and contained more varied wording. We further demonstrate that addressing errors and ambiguities from memory-based instructions is challenging, by evaluating state-of-the-art models alongside our baseline model with modularized perception and controls.


## 🛠 Setup and Installation

### 1. Set API Key

Before running the experiments, ensure your OpenAI API key is exported to your environment:

```bash
export OPENAI_API_KEY='your_api_key_here'
```

### 2. Install Dependencies

This project uses Poetry for dependency management. Install the required packages by running:

```bash
poetry install
```

---

## 📊 MMaze Dataset

The dataset is in `data/memorymaze.csv`.

---

## 🎮 MemoryMaze Environment

The benchmark relies on the Carla Environment. Follow the steps below to initialize the simulator and the API server.

### Download link

Download the Carla environment [here](https://drive.google.com/drive/folders/1xwgCQ8qbdZGJOXXiugdf-JtfOVRx2O3O?usp=sharing).

### 1. Launch Carla

Download the Carla Environment package, navigate to the folder, and execute the binaries:

```bash
bash CarlaUE4.sh
```

### 2. Start the API Server

Navigate to the simulator source directory:

```bash
cd simulator/src
```

Depending on the environment you wish to test, run one of the following commands:

#### **University Environment**

```bash
LOCATION=university uvicorn server:app --host 0.0.0.0 --port 8000
```

#### **Museum Environment**

* **Floor 5:**
```bash
LOCATION=museum FLOOR=5 uvicorn server:app --host 0.0.0.0 --port 8000
```


* **Floor 7:**
```bash
LOCATION=museum FLOOR=7 uvicorn server:app --host 0.0.0.0 --port 8000
```
