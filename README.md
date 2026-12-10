# SAGE: an RF Capture-the-Flag Testbed for Agentic Emanations Analysis
University at Albany, Team 2, INSuRE Fall 2026. The project was sponsored by the National Security Agency as problem ipbid-nsa-a062-001, with Drew Wilson, Bradford Kline and Alex Bearden as Technical Directors and Dr. Sanjay Goel as instructor and principal investigator. The team members are Reza Jari (technical lead), Enas Alnaseri, Bella Kinch, Fazal Hussain and Elijah Acero.

## Project Overview
This project investigates whether a tool-using Large Language Model (LLM) agent can analyze an unknown radio-frequency (RF) waveform and recover hidden information without being given the sequence of signal-processing steps required to solve it. The project will use a synthetic RF Capture-the-Flag (CTF) environment in which a hidden payload, such as a grayscale image or ASCII text, is embedded within a one-dimensional complex NumPy array.
The project is motivated by a recurring challenge in emanations security and TEMPEST-related research: an analyst may receive a captured waveform without knowing its structure and must determine which signal-processing operations and parameters will reveal the underlying information. Although individual operations such as Fast Fourier Transform (FFT), correlation, matched filtering, decimation, and reshaping are established techniques, determining the correct sequence of operations requires experimentation and expert judgment.

# Research Question
How can a tool-using LLM agent effectively analyze an unknown RF waveform and determine the sequence of signal-processing operations needed to recover a hidden payload?

## What’s in This Repository

Start with the run diagram to see how SAGE works, then open the notebook to see how I manually recovered an image from an RF signal.

| File | What it shows |
|---|---|
| [README.md](README.md) | The project overview, key findings, and my contributions to the NSA INSuRE team project. |
| [sage_one_run.png](sage_one_run.png) | A diagram of one SAGE run, showing how the runner sends a task to the model, calls tools through MCP, and feeds the results back to the model. |
| [IMG_02_ (1).ipynb](IMG_02_%20%281%29.ipynb) | My manual image recovery notebook. It shows how I used bit slicing, byte alignment, and entropy analysis to reconstruct a 236 × 313 image from an RF capture. |
| [REPORT.md](REPORT.md) | The written experiment report, with details on the setup, results, and what we learned from comparing runs. |
| [traces (1).py](traces%20%281%29.py) | Processes run logs into records of model turns and tool outputs so researchers can trace where a run went wrong. |
| [codebook (1).py](codebook%20%281%29.py) | Applies the team’s error categories to run traces, making it possible to compare failure patterns across runs and models. |
| [realtime.py](realtime.py) | The live watcher. It analyzes each run as it unfolds and flags likely causes of errors using only the turns available at that point. |
| [fix-client.yaml](fix-client.yaml) | The configuration for the client-fix experiment, including which model and run settings were used. |
| [fix_arms.py](fix_arms.py) | Analyzes the results across client-fix experiment conditions to show how often interface errors occurred under each setup. |

The analysis scripts were developed as part of the shared SAGE framework and may require additional framework modules and experiment logs to run.

# What Happened
SAGE tested whether LLM agents could recover hidden messages from radio signals by calling specialized tools. Across nine models, agents using the SAGE toolset recovered 322 of 540 hidden messages, compared with 2 of 540 using a Python tool alone. In a separate comparison on the same 18 RF captures, run twice per model, GPT-OSS verified 34 of 36 runs and Qwen verified 33 of 36.

The run logs showed where agents got stuck. Some wrote a tool call as text, while others tried to call a lookup action as if it were a tool. Preserving the model’s earlier reasoning reduced interface failures from 96 to 43. Two subsequent client fixes brought the count down from 43 to 8. Showing readable names alongside tool-result IDs also reduced incorrect descriptions of those results from 23% to 2%.

The team also tested whether these problems could be spotted while a run was still in progress. A live watcher flagged 534 of 534 root causes on the turn where they occurred. Across groups, the median first warning came 8–12 turns before the run ended.

Long-term memory helped with a specific interface problem. A rule that showed the model how to make a valid lookup call improved first attempts. The memory experiments did not show an increase in overall recovery success.
