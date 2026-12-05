# PS13: Smart Hospital Emergency Route Optimization Using ACO
### Design document draft (copy by hand, scan, and save as `designPS13_<GroupID>.pdf`, max 4 pages)

> Group ID: ______  Members: ______
> Tip: draw the Test Case 1 graph by hand at the top of page 1 (6 circles for departments, lines labelled with minutes).

---

## 1. Problem modelling
- The hospital is an **undirected weighted graph G = (V, E)**.
  - **V** = departments (node ids 0…n−1)
  - **E** = corridors
  - **w(u,v)** = travel time in minutes, always > 0
- **Goal:** find the simple path from source *s* to destination *d* with minimum total time.
- **Data structure:** an adjacency dictionary `graph[u] = {v: w}`, with each edge stored in both directions. Pheromone is kept in a dictionary keyed by the undirected edge `(min(u,v), max(u,v))`.
- **Heuristic desirability:** η(u,v) = 1 / w(u,v).

## 2. PEAS analysis
| | Hospital emergency navigation agent |
|---|---|
| **Performance measure** | Minimum total travel time from source to destination; path validity (no repeated departments, only existing corridors); closeness to the Dijkstra optimum; convergence speed (iterations to reach the best route); reliability over repeated runs; few dead-end ants |
| **Environment** | Hospital layout: departments (nodes), corridors (edges) and travel times (weights). The environment is fully observable, deterministic and static (times don't change during a run), and discrete. It's single-agent overall; inside ACO the ants are many cooperating simple agents |
| **Actuators** | Choosing the next corridor or department at each step; depositing and evaporating pheromone; outputting the final route and travel time |
| **Sensors** | Input file and keyboard: department list, corridor list with times, source and destination; at each step, the unvisited neighbours of the current department with their pheromone τ and heuristic η |

## 3. ACO design
**Transition rule** (ant at node i, choosing among unvisited neighbours N):
P(i→j) = [τ(i,j)^α · η(i,j)^β] / Σ_{k∈N} [τ(i,k)^α · η(i,k)^β]. The ant picks j by roulette-wheel selection.

**Pseudocode**
```
init τ(e) = τ0 for every corridor; best = ∞
for it = 1..Iterations:
    for ant = 1..m:
        path=[s], visited={s}
        while current ≠ d:
            N = unvisited neighbours of current
            if N empty: mark dead end, break     # ant stops
            choose j with probability P; move to j
        keep path if it reached d
    τ(e) ← (1−ρ)·τ(e)  for all e              # evaporation
    for each successful ant k: τ(e) += Q / L_k  on its edges   # deposit
    update best path / iteration where best was found
```
- No department is revisited, so every path is simple and the walk always ends.
- Dead-end ants deposit nothing and are counted.
- Two configurations are used: S1 (α=1, β=2, ρ=0.5) and S2 (α=2.5, β=1, ρ=0.3). Both use m=10 ants, 100 iterations, τ0=1 and Q=100.

**Dijkstra (reference):** a min-heap priority queue, O((V+E) log V). All equally short paths are also listed, because the samples have ties.

## 4. Error handling
- **Invalid node ids:** non-integer or undeclared ids in corridors, source or destination.
- **Bad travel times:** times ≤ 0 are rejected, as are non-numeric times.
- **Malformed input:** missing time, unknown text, missing END/sections, duplicate or self-loop corridors, missing or empty file.
- **Disconnected source and destination:** a BFS check runs before Dijkstra and ACO.
- **Dead-end ants:** handled inside ACO.
- **Run-time input:** source and destination are accepted while the program runs, and invalid entries are re-prompted up to 3 times.
- Each test case is handled on its own, so one bad case does not stop the others.

## 5. Results (seed 42; robustness = 30 runs per scenario)
| Test case | Dijkstra | ACO S1 best (optimal?) | ACO S2 best (optimal?) | S1 optimal runs / 30 | S2 optimal runs / 30 |
|---|---|---|---|---|---|
| TC1 (0→5) | 14 | 14 (yes), found it 1 | 14 (yes), found it 1 | 30 | 29 |
| TC2 (0→6) | 16 | **17 (no)** | 16 (yes), found it 1 | 22 | 24 |
| TC3 dead-end graph (0→5) | 12 | 12 (yes); 7 dead-end ants | 12 (yes); 4 dead-end ants | 30 | 28 |

- **Ties:** TC1 has 3 optimal 14-minute paths and TC2 has 2 optimal 16-minute paths. An ACO path that differs from Dijkstra's but has equal time is still optimal.
- **Convergence speed:** both scenarios find their best route within 1 to 2 iterations on average, and the colony settles (≥80% of ants on one route) by about iteration 2 to 3. Convergence is very fast.

## 6. Analysis: influence of α, β, ρ
- **Why convergence is so fast:** one ant deposits Q/L ≈ 100/14 ≈ 7, against τ0 = 1. After the first iteration, the corridors that were used carry far more pheromone than the rest, so the colony locks in almost immediately. On small graphs this is fast, but it risks **premature convergence** (settling too early on a route that isn't the best).
- **β (heuristic weight), the reason S1 fails on TC2:** at node 4, the 2-min corridor to 5 looks 4× more attractive than the 4-min corridor to 6 when β=2 ((1/2)² vs (1/4)²), but only 2× when β=1. So S1's greedy ants often take 4→5→6 (5 min) instead of 4→6 (4 min), giving 17 minutes. A high β is **short-sighted**: it optimises each step, not the whole route.
- **α (pheromone weight):** S2's α=2.5 strongly amplifies pheromone differences (exploitation, i.e. reusing what worked). Combined with low ρ=0.3 (slow forgetting), early choices persist. In TC2 (seed 42) S2 found 16 in iteration 1, but the colony then settled on another route, so 0/10 ants were on the best route at the end. The best-so-far record kept the optimum.
- **ρ (evaporation):** a high ρ (0.5, S1) forgets quickly, which gives more exploration in principle. A low ρ (0.3, S2) keeps memory longer, which gives more stable but less adaptive behaviour.
- **Does ACO reach the optimum?** Usually, but **not guaranteed**: 22–30 of 30 runs per case. Dijkstra is exact and deterministic. ACO is heuristic and stochastic, and its value is on large or changing networks where exact methods are costly.
- **Improvements:** an elitist ant (extra deposit on the best route), MAX-MIN Ant System (bounds on τ to avoid lock-in), and a smaller Q or larger τ0.

## 7. Alternate way of modelling the problem, and performance
**State-space search model (Uniform-Cost Search / A\*):**
- **States** = current department. **Actions** = take a corridor. **Step cost** = travel time.
- Expand the cheapest frontier state first.
- **Performance:**
  - **Complete and optimal** (guaranteed best route).
  - Deterministic.
  - **O((V+E) log V)** time, against ACO's O(I·m·V·d): 100 × 10 × walk length × branching.
  - No parameters to tune.
- With department coordinates, **A\*** (straight-line distance ÷ walking speed as the heuristic) would expand even fewer states.
- **Drawback:** a full re-run is needed when corridor times change, while ACO's pheromone can adapt to blocked or slow corridors.

**Representation alternative: adjacency matrix (n×n)**
- O(1) edge lookup, but O(V²) memory and an O(V) scan per step.
- That's worse for sparse hospital layouts; the adjacency list used here is O(V+E).

## 8. Complexity summary
| | Time | Space |
|---|---|---|
| Dijkstra | O((V+E) log V) | O(V+E) |
| ACO | O(I · m · L · d) where L = path length, d = max degree | O(V+E) (graph + pheromone) |
