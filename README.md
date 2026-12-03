# Zipf's Law & Gibrat City Size Simulator

**Zipf's Law** is an empirical regularity stating that when cities are ranked by population, a city's size $S$ is inversely proportional to its rank $R$ ($S_R \propto R^{-\zeta}$, with $\zeta \approx 1$), so the largest city is roughly twice as large as the second-largest, three times as large as the third, and so on.

To explain this pattern, this project simulates the step-by-step dynamics of two classic random-growth models:
* **Pure Gibrat Model:** Cities grow or shrink independently each period by random percentage shocks proportional to their current size, producing a log-normal distribution whose variance expands endlessly over time.
* **Gabaix Model (Reflected Gibrat):** Introduces a lower population bound ($S_{\min}$) acting as a reflecting barrier; preventing cities from shrinking indefinitely stabilizes the upper tail into a stationary power-law distribution that converges toward Zipf's Law ($\zeta = 1$).

## Visitors (Browser version)

If you just want to try the simulation directly in your browser without installing Python locally, open the web version on GitHub Pages:

[Open interactive simulator in browser](https://dariopuggioni.github.io/Zipf-s-law-simulation/)

*(Note: The interactive simulation you see in the browser is **HTML** code—specifically a self-contained `index.html` page with client-side logic and canvas rendering—rather than Python code.)*

## Run locally

To run the actual Python implementation on your machine, clone the repository and launch:

```bash
git clone [https://github.com/dariopuggioni/Zipf-s-law-simulation.git](https://github.com/dariopuggioni/Zipf-s-law-simulation.git)
cd Zipf-s-law-simulation
python3 app.py
