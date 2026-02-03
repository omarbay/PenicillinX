# Bioprocess Orchestrator

The central coordination hub ("The Brain") for the Agentic BioSystems platform.

## Architecture
The most important engineering requirement is Modularity. The Orchestrator should never know the specific inner workings of an Agent. It should only know how to communicate with it via a standardized interface.

Why? This allows us to swap out a "Simple Penicillin Model" for a "Complex CHO Model" (or future experimental models) without rewriting the core system.

 (http://www.industrialpenicillinsimulation.com/index.html) in python here https://pypi.org/project/pensimpy/  I checked and some links in the python package examples are not updated but I provided the matlab simulation directory.

The "Socket" Concept
The Core (Orchestrator): Acts as the "Socket." It manages the workflow, state, and user requests.

The Agents: Act as "Plugs." They encapsulate specific logic (e.g., Bayesian Optimization math).

## Focus

This repository focuses on **software infrastructure**, **backend communication**, and **overall integration** for the bioprocess platform.

## Tasks

### Orchestrator Implementation

Implement the Orchestrator to:
- Coordinate inter-agent communication
- Manage data flow between specialized agents
- Serve as the central coordination point for the multi-agent system

### Agent-to-Agent (A2A) Interfaces

Define standardized A2A interfaces by:
- Using a lightweight, standard protocol for agent communication
- Enabling future scalability
- Allowing easy delegation between the Orchestrator and specialized agents
