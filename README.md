[![FastAPI](https://img.shields.io/badge/FastAPI-005571?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-20232A?logo=react&logoColor=61DAFB)](https://react.dev/)
[![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![SphinxMix](https://img.shields.io/badge/SphinxMix-6E4C1E?logo=tor&logoColor=white)](https://github.com/Katzenpost/sphinxmix)
[![Scikit-learn](https://img.shields.io/badge/Scikit--Learn-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Uvicorn](https://img.shields.io/badge/Uvicorn-0A0A0A?logo=python&logoColor=white)](https://www.uvicorn.org/)

# Peer Based Mixing for Decentralized Federated Learning

Peer-based decentralized federated learning (DFL) over a stateless mixnet, with full control via FastAPI and a React
frontend.

---

## UnlinkableDFL paper artifacts

Download [UnlinkableDFL-artifacts.zip](artifacts/tdsc-2026/UnlinkableDFL-artifacts.zip?raw=true) and its [SHA-256 file](artifacts/tdsc-2026/UnlinkableDFL-artifacts.zip.sha256). The [artifact directory](artifacts/tdsc-2026/UnlinkableDFL-artifacts) also lets you browse the tables and code on GitHub.

### Download and verify

With Python 3 and either GNU sha256sum or macOS shasum, run the commands below from an empty directory.

```bash
base=https://raw.githubusercontent.com/Cyber-Tracer/DFL_PeerBasedMixing/main/artifacts/tdsc-2026
curl -fsSLO "$base/UnlinkableDFL-artifacts.zip"
curl -fsSLO "$base/UnlinkableDFL-artifacts.zip.sha256"
# Linux
sha256sum -c UnlinkableDFL-artifacts.zip.sha256
# macOS
# shasum -a 256 -c UnlinkableDFL-artifacts.zip.sha256
python3 -m zipfile -e UnlinkableDFL-artifacts.zip .
python3 UnlinkableDFL-artifacts/verify.py
```

The archive checksum covers the download. The included verifier checks every packaged file against SHA-256 and validates all CSV headers and row counts using the Python standard library.

### Results covered by the artifacts

The 12 CSV tables contain 216 aggregate rows for checking and recreating selected reported summaries from the supplied values.

| Experiments | Results available |
| --- | --- |
| EX-1 | Conformance diagnostic counts by load |
| EX-2 | Selected A2[U] linking success, opportunity baselines and intervals |
| EX-3e | Paired delivery and round-opening interval changes |
| EX-5b, EX-9 and EX-9b | Content-linking and learning summary tables |
| EX-6 | FragKrum accuracy and infeasible-range summaries |
| EX-7 | Four WAN profiles with timing, accuracy and traffic summaries |
| EX-8 | Model costs, learning utility and Fedstellar baseline summaries |
| EX-9 bandwidth | Per-node-round sent bytes and model-origin packet counts |

The [manifest](artifacts/tdsc-2026/UnlinkableDFL-artifacts/MANIFEST.json) records the table schemas and source commits. The platform tar files support source inspection at the pinned S1, S2 and T-E versions. The [offline estimators](artifacts/tdsc-2026/UnlinkableDFL-artifacts/evaluation) support recomputing statistics when run-level inputs are available. End-to-end training, attack execution and re-scoring require the original run environments and inputs.

---

## Table of Contents

- [UnlinkableDFL paper artifacts](#unlinkabledfl-paper-artifacts)
- [Features](#features)
- [Quickstart](#quickstart)
- [Project Structure](#project-structure)
- [Useful Commands](#useful-commands)
- [Main Technologies Used](#main-technologies-used)

---

## Features

- Peer-based DFL simulation using Docker
- Stateless mixnet communication based on
- Federated learning over encrypted transport
- FastAPI backend for node management
- React frontend for UI control
- Inline acknowledgments and message tracking

---

## Main Technologies Used

- [FastAPI](https://fastapi.tiangolo.com/) — Python async web framework for backend management
- [React.js](https://react.dev/) — Frontend JavaScript library for building user interfaces
- [Docker](https://www.docker.com/) — Containerization for node simulation
- [SphinxMix](https://sphinxmix.readthedocs.io/en/latest/) — Mixnet packet format used for anonymous routing
- [Scikit-learn](https://scikit-learn.org/) — For machine learning models
- [Uvicorn](https://www.uvicorn.org/) — ASGI server used to run FastAPI apps

---

## Quickstart

### 1. Clone the repository

```bash
git clone 
cd DFL_PeerBasedMixing
```

### 2. Build the Docker image for nodes

```bash
docker build -t dfl_node ./node
```

*or for debugging purposes*

```bash
docker build -t dfl_node ./node --progress=plain --no-cache
```

### 3. Install Python requirements

```bash
pip install -r requirements.txt
```

### 4. Start the FastAPI backend

```bash
uvicorn manager.app:app --host 0.0.0.0 --port 8000
```

Backend runs at [http://localhost:8000](http://localhost:8000).

### 5. Install Node.js and set up the React frontend

```bash
sudo apt install npm
npm install --prefix frontend
```

### 6. Start the React frontend

```bash
npm start --prefix frontend
```

Frontend runs at [http://localhost:3000](http://localhost:3000).

---

## Project Structure

```bash
DFL_PeerBasedMixing/
├── node/        # Dockerized node logic
├── manager/     # FastAPI backend for node control
├── experiments/ # Jupyter Notebooks and figures
├── metrics/     # Automatically recorded time-series
└── frontend/    # React frontend interface
```

---
