# Design Document – PS13 (draft to handwrite)

**Smart Hospital Emergency Response Route Optimization Using ACO**
Group: G___ · Course: AIMLCZG557 · Limit: 4 handwritten pages

> Draft notes. Rewrite in your own words, and replace the run figures in
> section 4 with the ones in the `outputPS13.txt` you actually submit.

---

## 1. Problem and model (≈ ¼ page)

- Hospital = undirected weighted graph G(V, E). Node = department, edge = corridor, weight w_ij = travel time of corridor i–j in minutes (> 0).
- Goal: a path from source s to destination d with minimum total travel time. s and d are entered at run time.
- Data structures:
  - adjacency dictionary `adj[u][v] = w` (fast neighbour lookup, sparse graph)
  - pheromone dictionary keyed by undirected edge `(min(u,v), max(u,v))`
  - min-heap (priority queue) for Dijkstra
- Small sketch of the test case 1 graph with weights goes here.

## 2. PEAS analysis (≈ ½ page)

| Element | Description |
|---|---|
| **Performance measure** | Total travel time of the route (minimise); whether the route is valid (reaches d, no repeated department); closeness to the Dijkstra optimum; iterations needed to converge; no crash on bad input |
| **Environment** | Hospital layout: departments, corridors, travel times, source and destination. Fully observable, deterministic, sequential, static, discrete, single agent (the colony acts as one decision maker); the agent's own search is stochastic |
| **Actuators** | Moving an ant to a neighbouring department; depositing pheromone on corridors; evaporating pheromone; reporting the chosen route to staff (screen and output file) |
| **Sensors** | Input file reader (departments, corridors, times); run-time source/destination entry; current node, unvisited neighbours, corridor travel time and pheromone level on each outgoing corridor |

## 3. ACO design (≈ 1 page)

**Initialisation:** every edge gets pheromone τ_ij = τ₀ = 1.0. Heuristic η_ij = 1 / w_ij (1 / cost of link (i, j)).

**Path construction (each ant, each iteration):**
1. Ant k starts at s and records it in visit_k (its visited-nodes table).
2. From node i, the candidates are the neighbours h of i with h ∉ visit_k.
3. Choose next node j with the next node transition probability

   NTP_ij = [τ_ij^α · η_ij^β] / Σ over h ∉ visit_k of [τ_ih^α · η_ih^β]

4. Stop when j = d (success) or when no unvisited neighbour is left (dead end).

**Pheromone update (end of each iteration):**
- Evaporation and reinforcement together: τ_ij(new) = (1 − ρ) · τ_ij(old) + Σ over ants k of Δτ_ij^k
- Δτ_ij^k = Q / f_k if ant k passes i and j, otherwise 0, where f_k is the route cost (total travel time) of ant k
- Dead-end ants deposit nothing, so dead-end corridors fade away.

**Tracking:** best path so far, iteration where it was first found, mean ant travel time per iteration, and the path most ants follow (colony convergence = iteration after which this path stops changing).

**Reference:** Dijkstra's algorithm with a min-heap gives the true optimum. Ties are broken by node order so the result is repeatable.

**Error handling:**

| Problem | Handling |
|---|---|
| Invalid / undeclared node id | rejected with line number |
| Zero or negative travel time | rejected with line number |
| Malformed edge, non-numeric time, duplicate edge, self-loop, empty file | rejected with message |
| Invalid source/destination typed by user | re-prompted (3 attempts) |
| Source and destination disconnected | detected by Dijkstra before ACO; "no route exists" |
| Ant reaches a dead end | ant discarded, no pheromone deposited |
| Missing input file | message, no crash |

One bad test case does not stop the others in the same file.

**Complexity:** ACO is O(I · N · E) for I iterations and N ants (each ant visits at most V nodes and scans their neighbours), plus O(E) evaporation per iteration. Dijkstra is O((V + E) log V).

## 4. Results and comparison (≈ 1¼ pages)

Parameters: N = 10 ants, 100 iterations, τ₀ = 1, Q = 100.
Scenario 1: α = 1.0, β = 2.0, ρ = 0.5. Scenario 2: α = 2.5, β = 1.0, ρ = 0.3.

**Submitted run (from outputPS13.txt):**

| Test case | Algorithm | Best time | Optimal? | Found at iteration | Colony converged on |
|---|---|---|---|---|---|
| 1 (0 → 5) | Dijkstra | 14 | yes | – | – |
| 1 | ACO Scenario 1 | 14 | yes | 1 | 14-min path, from iteration 1 |
| 1 | ACO Scenario 2 | 14 | yes | 1 | 14-min path, from iteration 1 |
| 2 (0 → 6) | Dijkstra | 16 | yes | – | – |
| 2 | ACO Scenario 1 | 16 | yes | 1 | 17-min path, from iteration 1 |
| 2 | ACO Scenario 2 | 16 | yes | 1 | 17-min path, from iteration 2 |

Mean ant travel time, iteration 1 → iteration 5 (seed 42):
TC1: S1 15.2 → 14.0, S2 15.1 → 14.0. TC2: S1 18.6 → 17.5, S2 18.5 → 17.0.

Test case 3 (dead-end branch via Blood Bank and Mortuary, 0 → 5): Dijkstra 12; both ACO scenarios find 12 in iteration 1; 13 (S1) and 6 (S2) of 1000 ants hit the dead end and deposit nothing. Test cases 4–11 are the error cases (disconnected, zero/negative time, invalid id, undeclared node, malformed line, duplicate edge, self-loop, bad destination, no corridors): each prints its own message and the run continues.

**Reliability over 200 runs (seeds 0–199; printed in outputPS13.txt):**

| Test case | Scenario | Best path optimal | Colony ends on optimal path |
|---|---|---|---|
| 1 | 1 | 200 / 200 | 200 / 200 |
| 1 | 2 | 199 / 200 | 188 / 200 |
| 2 | 1 | 163 / 200 | 0 / 200 |
| 2 | 2 | 160 / 200 | 21 / 200 |
| 3 | 1 | 198 / 200 | 198 / 200 |
| 3 | 2 | 182 / 200 | 169 / 200 |

**Analysis points:**

- **Minimum travel time:** Dijkstra always returns the optimum (14 and 16). ACO matched it in the submitted run, but only in about 80% of runs for test case 2. ACO gives no optimality guarantee.
- **Several optimal paths exist:** TC1 has three 14-minute paths, TC2 has two 16-minute paths, so ACO may report a different path of equal cost.
- **Convergence speed:** the graphs are tiny, so 10 ants usually hit the best path in iteration 1–2. Q = 100 is large against τ₀ = 1 (each ant adds Q / f_k ≈ 6–7 per edge), so the first iteration's paths dominate at once and the colony locks in within a few iterations. The remaining ~95 iterations add nothing.
- **Why the colony settles on 17 minutes in TC2:** at node 4 the ant chooses between node 5 (2 min) and node 6 (4 min). The heuristic prefers node 5, giving 0→1→2→3→4→5→6 = 17. The reward difference between a 16- and 17-minute path (Q/16 vs Q/17) is too small to correct this, so the locally greedy route wins. The best-so-far record still keeps the 16-minute path when any ant finds it.
- **Influence of β (heuristic):** high β (Scenario 1) makes ants greedy for short corridors. This gives reliable results on TC1 (200 / 200), but it never escapes the greedy trap on TC2 (0 / 200).
- **Influence of α (pheromone):** high α (Scenario 2) makes ants follow whatever was reinforced first. Whichever route is reinforced first is amplified, so the colony sometimes locks onto the true optimum in TC2 (21 / 200) but sometimes onto a worse path in TC1 (188 / 200) and TC3 (169 / 200). It is less predictable than S1.
- **Influence of ρ (evaporation):** ρ = 0.5 forgets old trails quickly; ρ = 0.3 keeps them longer, which strengthens the lock-in effect of high α. Neither value is enough here to prevent stagnation because the deposit is so large.
- **Overall:** for a small static graph Dijkstra is faster, exact and deterministic. ACO becomes worthwhile when the graph is large or corridor times change, since pheromone trails adapt without restarting.

## 5. Alternate model and performance implications (≈ ½ page)

**Alternate model: state-space search solved with A\*.**

- State = current department; action = walk along a corridor; step cost = travel time; goal test = current department is the destination.
- A\* expands the node with the lowest f(n) = g(n) + h(n). h(n) = an admissible estimate of the remaining time, for example straight-line distance between departments divided by maximum walking speed (needs floor-plan coordinates). With h(n) = 0 it becomes Uniform Cost Search (Dijkstra).

| Aspect | ACO (chosen) | A\* state-space search |
|---|---|---|
| Optimality | not guaranteed; can stagnate on a near-optimal path | guaranteed with an admissible heuristic |
| Time | O(I · N · E), fixed cost of 1000 ant walks here | O((V + E) log V) worst case, usually far fewer expansions |
| Memory | O(E) pheromone table | O(V) open/closed lists |
| Repeatability | stochastic, differs per run | deterministic |
| Changing corridor times / blocked corridors | adapts gradually by evaporation and new deposits | must re-run the search |
| Extra data needed | none | department coordinates for the heuristic |

Implication: for this small, static hospital graph A\* would be faster and always optimal. ACO costs more computation and may be slightly sub-optimal, but it suits a dynamic or much larger hospital network and gives several good alternative routes.

---

### Checklist before scanning

- [ ] Graph sketch included
- [ ] Figures in section 4 match the submitted `outputPS13.txt`
- [ ] Within 4 pages
- [ ] File name `designPS13_<group id>.pdf`
