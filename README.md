# Zipf's Law & Gibrat City Size Simulator

**Zipf's Law** is an empirical regularity stating that when cities are ranked by population, a city's size $S$ is inversely proportional to its rank $R$ ($S_R \propto R^{-\zeta}$, with $\zeta \approx 1$), so the largest city is roughly twice as large as the second-largest, three times as large as the third, and so on.

To explain this pattern, this project simulates the step-by-step dynamics of two classic random-growth models:
* **Pure Gibrat Model:** Cities grow or shrink independently each period by random percentage shocks proportional to their current size, producing a log-normal distribution whose variance expands endlessly over time.
* **Gabaix Model (Reflected Gibrat):** Introduces a lower population bound ($S_{\min}$) acting as a reflecting barrier; preventing cities from shrinking indefinitely stabilizes the upper tail into a stationary power-law distribution that converges toward Zipf's Law ($\zeta = 1$).

## Run in your browser (GitHub Codespaces)

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/dariopuggioni/Zipf-s-law-simulation)

All dependencies and the graphical desktop environment are configured automatically. Once the Codespace finishes loading, run:

```bash
python3 app.py
