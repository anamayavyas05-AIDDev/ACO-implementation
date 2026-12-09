"""
AIMLCZG557 - Assignment 1 - PS13
Smart Hospital Emergency Response Route Optimization Using ACO

The hospital is an undirected weighted graph (node = department, edge =
corridor, weight = travel time in minutes). This program:
  1. reads one or more test cases from an input file,
  2. accepts the source and destination department at run time,
  3. computes the reference optimum with Dijkstra's algorithm,
  4. runs Ant Colony Optimization (Ant System) for two parameter scenarios,
  5. compares the results and writes everything to an output file.

Usage:
    python PS13_ACO.py [input_file] [output_file]
    (defaults: inputPS13.txt, outputPS13.txt)

Input file format (blank lines and lines starting with '#' are ignored):
    TEST CASE 1
    NODES
    0, Emergency Department
    1, Diagnostic Laboratory
    EDGES
    0-1, 4
    SOURCE: 0
    DESTINATION: 1

  * NODES lines      : <node id>, <department name>
                       (header may also be DEPARTMENTS)
  * EDGES lines      : <node id>-<node id>, <travel time>   (also "0 1 4")
                       (header may also be CORRIDORS)
  * TESTCASE or TEST CASE starts a case; an optional END line closes it.
  * SOURCE/DESTINATION are optional defaults; the program always prompts
    for them and uses the default only when the user just presses Enter.
"""

import heapq
import random
import re
import sys

# --------------------------------------------------------------------------
# Configuration given in the problem statement
# --------------------------------------------------------------------------
DEFAULT_INPUT_FILE = "inputPS13.txt"
DEFAULT_OUTPUT_FILE = "outputPS13.txt"

SCENARIOS = [
    {"name": "Scenario 1", "ants": 10, "iterations": 100, "tau0": 1.0,
     "q": 100.0, "alpha": 1.0, "beta": 2.0, "rho": 0.5},
    {"name": "Scenario 2", "ants": 10, "iterations": 100, "tau0": 1.0,
     "q": 100.0, "alpha": 2.5, "beta": 1.0, "rho": 0.3},
]

# Fixed seed -> the main run (and therefore outputPS13.txt) is reproducible.
# Set to None for a different stochastic search on every run.
RANDOM_SEED = 42

# Reliability study: ACO is repeated with seeds 0 .. RELIABILITY_RUNS-1 to
# measure how often it reaches the optimum (it is stochastic, no guarantee).
RELIABILITY_RUNS = 200

# Accepted spellings of the section headers in the input file.
NODE_HEADERS = {"NODES", "DEPARTMENTS", "HOSPITAL DEPARTMENTS"}
EDGE_HEADERS = {"EDGES", "CORRIDORS", "CORRIDOR TRAVEL TIMES",
                "CORRIDOR TRAVEL TIMES (MINUTES)"}

MAX_PROMPT_ATTEMPTS = 3      # re-prompts allowed for an invalid node id
ARROW = " → "           # " -> " separator used when printing paths


class GraphInputError(Exception):
    """Raised for any invalid, malformed or inconsistent input."""


# --------------------------------------------------------------------------
# Small formatting helpers
# --------------------------------------------------------------------------
def fmt(value):
    """Format a travel time without a trailing '.0' for whole numbers."""
    value = float(value)
    return str(int(value)) if value.is_integer() else f"{value:g}"


def format_path(path):
    """Return a path such as '0 -> 1 -> 2' using the arrow separator."""
    return ARROW.join(str(node) for node in path)


def path_cost(graph, path):
    """Total travel time of a path (sum of its corridor weights)."""
    return sum(graph["adj"][u][v] for u, v in zip(path, path[1:]))


def cost_breakdown(graph, path):
    """Return e.g. '4 + 2 + 3 = 9 minutes' for a path."""
    weights = [graph["adj"][u][v] for u, v in zip(path, path[1:])]
    if not weights:
        return "0 minutes"
    return f"{' + '.join(fmt(w) for w in weights)} = {fmt(sum(weights))} minutes"


def node_label(graph, node):
    """Return 'id (department name)' for a node."""
    return f"{node} ({graph['names'].get(node, 'Node ' + str(node))})"


# --------------------------------------------------------------------------
# Input parsing and validation
# --------------------------------------------------------------------------
def parse_node_id(token, line_no):
    """Convert a token to a non-negative integer node id or raise an error."""
    if not re.fullmatch(r"\d+", token):
        raise GraphInputError(
            f"line {line_no}: invalid node identifier '{token}' "
            "(must be a non-negative integer)")
    return int(token)


SEED_LINE = re.compile(r"^SEED\s*[:=]?\s*-?\d+$", re.IGNORECASE)

# Column-heading rows of the table layout used in the problem statement:
# they sit under a section header and carry no data, so they are skipped.
COLUMN_HEADINGS = re.compile(
    r"^(NODE\s+DEPARTMENT|EDGE\s+TRAVEL\s*TIME)(\s*\(.*\))?$", re.IGNORECASE)


def find_seed(lines):
    """Return the integer from an optional 'SEED: <n>' line, else None."""
    for raw in lines:
        text = raw.strip()
        if SEED_LINE.match(text):
            return int(re.search(r"-?\d+", text).group())
    return None


def split_test_cases(lines):
    """
    Split the raw file lines into blocks, one per 'TEST CASE' header.
    Returns a list of (title, [(line_no, text), ...]).
    A file without any header is treated as a single test case.
    """
    blocks = []
    current = None
    for line_no, raw in enumerate(lines, start=1):
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        if SEED_LINE.match(text):        # optional global seed, see find_seed
            continue
        if re.match(r"^TEST\s*CASE\b", text, re.IGNORECASE):
            current = (text, [])
            blocks.append(current)
            continue
        if current is None:
            current = ("TEST CASE 1", [])
            blocks.append(current)
        current[1].append((line_no, text))
    return blocks


def parse_test_case(block_lines):
    """
    Build a graph from the lines of one test case.

    Returns a dict:
        names  : {node id: department name}
        adj    : {node id: {neighbour id: travel time}}   (undirected)
        source : default source from the file or None
        dest   : default destination from the file or None
    Raises GraphInputError on any malformed or invalid content.
    """
    names = {}
    edges = []                       # (u, v, weight, line_no)
    defaults = {"source": None, "dest": None}
    section = None

    for line_no, text in block_lines:
        upper = text.upper()

        # ---- section headers (several spellings accepted) ------------------
        header = upper.rstrip(":").strip()
        if header in NODE_HEADERS:
            section = "nodes"
            continue
        if header in EDGE_HEADERS:
            section = "edges"
            continue
        if header == "END":              # optional end-of-test-case marker
            continue
        if COLUMN_HEADINGS.match(text):  # "Node  Department" / "Edge  Travel time"
            continue

        # ---- optional default source / destination ----------------------
        match = re.match(r"^(SOURCE|DESTINATION)\s*[:=]?\s*(\S*)", text,
                         re.IGNORECASE)
        if match:
            key = "source" if match.group(1).upper() == "SOURCE" else "dest"
            if not match.group(2):
                raise GraphInputError(
                    f"line {line_no}: {match.group(1)} has no node id")
            defaults[key] = match.group(2)   # validated when it is used
            continue

        # ---- node line: "<id>, <name>" -----------------------------------
        if section == "nodes":
            parts = re.split(r"\s*[,:]\s*|\s+", text, maxsplit=1)
            node = parse_node_id(parts[0], line_no)
            if node in names:
                raise GraphInputError(
                    f"line {line_no}: duplicate node identifier {node}")
            name = parts[1].strip() if len(parts) > 1 else ""
            names[node] = name or f"Node {node}"
            continue

        # ---- edge line: "<u>-<v>, <time>" --------------------------------
        if section == "edges":
            match = re.fullmatch(
                r"(\S+?)\s*(?:[-–—,]|\s)\s*(\S+?)\s*(?:[,:]|\s)\s*(\S+)",
                text)
            if not match:
                raise GraphInputError(
                    f"line {line_no}: malformed edge '{text}' "
                    "(expected '<node>-<node>, <travel time>')")
            u = parse_node_id(match.group(1), line_no)
            v = parse_node_id(match.group(2), line_no)
            try:
                weight = float(match.group(3))
            except ValueError:
                raise GraphInputError(
                    f"line {line_no}: travel time '{match.group(3)}' "
                    "is not a number") from None
            if weight != weight or weight in (float("inf"), float("-inf")):
                raise GraphInputError(
                    f"line {line_no}: travel time must be a finite number")
            if weight <= 0:
                raise GraphInputError(
                    f"line {line_no}: travel time must be positive, "
                    f"got {match.group(3)} for edge {u}-{v}")
            if u == v:
                raise GraphInputError(
                    f"line {line_no}: self-loop on node {u} is not allowed")
            edges.append((u, v, weight, line_no))
            continue

        raise GraphInputError(
            f"line {line_no}: unexpected text '{text}' outside a "
            "NODES or EDGES section")

    if not edges:
        raise GraphInputError("graph has no edges (empty or malformed input)")

    # If no NODES section was supplied, infer the nodes from the edges.
    infer_nodes = not names
    adj = {node: {} for node in names}
    for u, v, weight, line_no in edges:
        for node in (u, v):
            if node not in adj:
                if not infer_nodes:
                    raise GraphInputError(
                        f"line {line_no}: edge {u}-{v} uses undeclared "
                        f"node identifier {node}")
                adj[node] = {}
                names[node] = f"Node {node}"
        if v in adj[u]:
            raise GraphInputError(
                f"line {line_no}: duplicate edge {u}-{v}")
        adj[u][v] = weight
        adj[v][u] = weight           # corridors are bidirectional

    return {"names": names, "adj": adj,
            "source": defaults["source"], "dest": defaults["dest"]}


def validate_node(graph, token, role):
    """Check that a user/file supplied token is an existing node id."""
    token = str(token).strip()
    if not re.fullmatch(r"\d+", token):
        raise GraphInputError(
            f"invalid {role} node identifier '{token}' "
            "(must be a non-negative integer)")
    node = int(token)
    if node not in graph["adj"]:
        valid = ", ".join(str(n) for n in sorted(graph["adj"]))
        raise GraphInputError(
            f"{role} node {node} does not exist (valid nodes: {valid})")
    return node


def prompt_node(graph, role, default):
    """
    Ask the user for the source or destination node at run time.
    Pressing Enter accepts the default from the input file (if any).
    Invalid entries are re-prompted up to MAX_PROMPT_ATTEMPTS times.
    """
    hint = f" [default {default}]" if default is not None else ""
    last_error = None
    for _ in range(MAX_PROMPT_ATTEMPTS):
        end_of_input = False
        try:
            raw = input(f"Enter {role} node{hint}: ").strip()
        except EOFError:             # non-interactive run: use the default
            raw, end_of_input = "", True
        if raw == "":
            if default is None:
                last_error = GraphInputError(f"no {role} node was provided")
                if end_of_input:
                    break
                print(f"  Error: {last_error}")
                continue
            raw = default
        try:
            return validate_node(graph, raw, role)
        except GraphInputError as error:
            last_error = error
            if end_of_input:
                break
            print(f"  Error: {error}")
    raise last_error


# --------------------------------------------------------------------------
# Dijkstra's algorithm (reference optimum)
# --------------------------------------------------------------------------
def dijkstra(graph, source, dest):
    """
    Shortest path from source to dest.
    Returns (cost, path), or (None, None) when dest is unreachable.
    When several paths share the minimum travel time, the one whose node
    sequence is smallest (e.g. 0-1-2 before 0-1-3) is returned so that the
    reference result is deterministic.
    """
    adj = graph["adj"]
    best = {source: (0.0, (source,))}        # node -> (distance, path)
    heap = [(0.0, (source,))]
    done = set()

    while heap:
        dist, path = heapq.heappop(heap)
        u = path[-1]
        if u in done:
            continue
        done.add(u)
        if u == dest:
            return dist, list(path)
        for v, weight in adj[u].items():
            if v in done:
                continue
            candidate = (dist + weight, path + (v,))
            if v not in best or candidate < best[v]:
                best[v] = candidate
                heapq.heappush(heap, candidate)

    return None, None


def all_optimal_paths(graph, source, dest, optimum, limit=10):
    """
    List up to `limit` paths whose travel time equals the optimum (ties).
    Uses Dijkstra distances from the source and walks back from dest over
    corridors that lie on some shortest path. Paths are sorted by node order.
    """
    adj = graph["adj"]
    dist = {source: 0.0}
    heap = [(0.0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist.get(u, float("inf")):
            continue
        for v, weight in adj[u].items():
            if d + weight < dist.get(v, float("inf")) - 1e-12:
                dist[v] = d + weight
                heapq.heappush(heap, (dist[v], v))

    found = []

    def walk_back(node, tail):
        if node == source:
            found.append([source] + tail)
            return
        for prev in sorted(adj[node]):
            if (prev in dist
                    and abs(dist[prev] + adj[prev][node] - dist[node]) < 1e-9):
                walk_back(prev, [node] + tail)

    walk_back(dest, [])
    found.sort()
    return found[:limit], len(found)


# --------------------------------------------------------------------------
# Ant Colony Optimization (Ant System)
# --------------------------------------------------------------------------
def edge_key(u, v):
    """Undirected edge key so that (u, v) and (v, u) share one pheromone."""
    return (u, v) if u < v else (v, u)


def construct_ant_path(graph, pheromone, source, dest, alpha, beta, rng):
    """
    Let one ant walk from source towards dest.

    At each node the ant picks an unvisited neighbour j with probability
        p(i, j) ~ tau(i, j)^alpha * eta(i, j)^beta,  eta = 1 / travel time.
    The ant stops when it reaches dest or when no unvisited neighbour
    remains (dead end). Returns the path, or None for a dead-end ant.
    """
    adj = graph["adj"]
    path = [source]
    visited = {source}
    current = source

    while current != dest:
        candidates = [n for n in adj[current] if n not in visited]
        if not candidates:
            return None                              # dead end
        weights = [
            (pheromone[edge_key(current, n)] ** alpha)
            * ((1.0 / adj[current][n]) ** beta)
            for n in candidates
        ]
        if sum(weights) <= 0.0:                      # numeric underflow guard
            weights = [1.0] * len(candidates)
        current = rng.choices(candidates, weights=weights, k=1)[0]
        path.append(current)
        visited.add(current)
    return path


def update_pheromone(pheromone, successful_paths, rho, q):
    """
    Evaporate all trails, then let every successful ant deposit Q / L
    on each edge of its path (L = total travel time of that path).
    """
    for key in pheromone:
        pheromone[key] *= (1.0 - rho)
    for path, cost in successful_paths:
        deposit = q / cost
        for u, v in zip(path, path[1:]):
            pheromone[edge_key(u, v)] += deposit


def run_aco(graph, source, dest, params, rng):
    """
    Run ACO for one parameter scenario.

    Returns a dict with:
        path, cost      : best path found by any ant and its travel time
        best_iter       : iteration at which that best path was first found
        final_path/cost : path followed by most ants in the last iteration
        final_share     : number of ants on that path in the last iteration
        conv_iter       : iteration from which the most-followed path no
                          longer changed (colony convergence)
        history         : best-so-far travel time after each iteration
        mean_history    : mean travel time of the ants in each iteration
        dead_ends       : number of ants that hit a dead end
    """
    pheromone = {}
    for u, neighbours in graph["adj"].items():
        for v in neighbours:
            pheromone[edge_key(u, v)] = params["tau0"]

    best_path, best_cost, best_iter = None, None, None
    history = []          # best-so-far cost after each iteration
    mean_history = []     # mean ant travel time in each iteration
    popular = []          # (path, cost, ants on it) most followed per iteration
    dead_ends = 0

    for iteration in range(1, params["iterations"] + 1):
        successful = []
        for _ in range(params["ants"]):
            path = construct_ant_path(graph, pheromone, source, dest,
                                      params["alpha"], params["beta"], rng)
            if path is None:
                dead_ends += 1       # dead-end ants deposit no pheromone
                continue
            successful.append((path, path_cost(graph, path)))

        update_pheromone(pheromone, successful, params["rho"], params["q"])

        counts = {}
        for path, cost in successful:
            if best_cost is None or cost < best_cost:
                best_path, best_cost, best_iter = path, cost, iteration
            key = tuple(path)
            counts[key] = (cost, counts.get(key, (cost, 0))[1] + 1)
        history.append(best_cost)
        if successful:
            mean_history.append(
                sum(cost for _, cost in successful) / len(successful))
            # most ants first; ties -> lower travel time, then node order
            top = min(counts, key=lambda k: (-counts[k][1], counts[k][0], k))
            popular.append((top, counts[top][0], counts[top][1]))
        else:
            mean_history.append(None)
            popular.append((None, None, 0))

    # Convergence: first iteration from which the most-followed path stays
    # the same until the last iteration.
    final_path, final_cost, final_share = popular[-1]
    conv_iter = None
    if final_path is not None:
        conv_iter = params["iterations"]
        while conv_iter > 1 and popular[conv_iter - 2][0] == final_path:
            conv_iter -= 1

    return {"path": best_path, "cost": best_cost, "best_iter": best_iter,
            "final_path": list(final_path) if final_path else None,
            "final_cost": final_cost, "final_share": final_share,
            "conv_iter": conv_iter, "history": history,
            "mean_history": mean_history, "dead_ends": dead_ends,
            "total_ants": params["ants"] * params["iterations"]}


def reliability_study(graph, source, dest, params, optimum, runs):
    """
    Repeat ACO with seeds 0 .. runs-1 and count how often
      * the best path found by any ant has the optimal travel time, and
      * the path most ants follow at the end (colony) has the optimal time.
    Returns (best_ok, colony_ok).
    """
    best_ok = colony_ok = 0
    for seed in range(runs):
        result = run_aco(graph, source, dest, params, random.Random(seed))
        if result["cost"] is not None and abs(result["cost"] - optimum) < 1e-9:
            best_ok += 1
        if (result["final_cost"] is not None
                and abs(result["final_cost"] - optimum) < 1e-9):
            colony_ok += 1
    return best_ok, colony_ok


# Debug helper used only while testing (kept commented out for submission).
# def debug_print_pheromone(pheromone):
#     for (u, v), tau in sorted(pheromone.items()):
#         print(f"    tau[{u}-{v}] = {tau:.4f}")


# --------------------------------------------------------------------------
# Report generation
# --------------------------------------------------------------------------
def describe_graph(graph):
    """Lines listing the departments and corridors of a test case."""
    lines = ["Hospital departments:"]
    for node in sorted(graph["names"]):
        lines.append(f"  {node} : {graph['names'][node]}")
    lines.append("Corridor travel times (minutes):")
    for u in sorted(graph["adj"]):
        for v in sorted(graph["adj"][u]):
            if u < v:
                lines.append(f"  {u}-{v} : {fmt(graph['adj'][u][v])}")
    return lines


def describe_aco(graph, params, result, optimum):
    """Lines describing the outcome of one ACO scenario."""
    lines = [
        f"ACO {params['name'].upper()}",
        f"  Parameters : ants={params['ants']}, "
        f"iterations={params['iterations']}, "
        f"initial pheromone={fmt(params['tau0'])}, Q={fmt(params['q'])}, "
        f"alpha={fmt(params['alpha'])}, beta={fmt(params['beta'])}, "
        f"rho={fmt(params['rho'])}",
    ]
    if result["path"] is None:
        lines.append("  No ant reached the destination in any iteration.")
        return lines

    reached = abs(result["cost"] - optimum) < 1e-9
    if result["final_path"] is None:
        final = "no ant reached the destination in the last iteration"
    else:
        final = (f"{format_path(result['final_path'])} "
                 f"({fmt(result['final_cost'])} minutes, "
                 f"{result['final_share']} of {params['ants']} ants in the "
                 f"last iteration, unchanged since iteration "
                 f"{result['conv_iter']})")
    checkpoints = sorted({1, 5, 10, 25, 50, params["iterations"]}
                         & set(range(1, params["iterations"] + 1)))

    def trace_of(series):
        return ", ".join(
            f"it{i}={series[i - 1]:.1f}" if series[i - 1] is not None
            else f"it{i}=none" for i in checkpoints)
    lines += [
        f"  Best travel time    : {fmt(result['cost'])} minutes",
        f"  Path                : {format_path(result['path'])}",
        f"  Total Travel Time   : {cost_breakdown(graph, result['path'])}",
        f"  Best path found at  : iteration {result['best_iter']}",
        f"  Colony converged on : {final}",
        f"  Reached optimum     : {'Yes' if reached else 'No'}",
        f"  Dead-end ants       : {result['dead_ends']} of "
        f"{result['total_ants']}",
        f"  Best-so-far trace   : {trace_of(result['history'])}",
        f"  Mean ant time trace : {trace_of(result['mean_history'])}",
    ]
    return lines


def describe_comparison(results, optimum):
    """Comparison table of Dijkstra and every ACO scenario."""
    header = (f"  {'Algorithm':<18}{'Time (min)':<12}{'Optimal?':<10}"
              f"{'Found at iter':<15}{'Converged at iter':<19}"
              f"{'Converged time':<16}{'Gap':<6}")
    lines = ["PERFORMANCE COMPARISON", header, "  " + "-" * (len(header) - 2),
             f"  {'Dijkstra':<18}{fmt(optimum):<12}{'Yes':<10}"
             f"{'-':<15}{'-':<19}{fmt(optimum):<16}{'0':<6}"]
    for params, result in results:
        name = f"ACO {params['name']}"
        if result["cost"] is None:
            lines.append(f"  {name:<18}{'-':<12}{'No':<10}"
                         f"{'-':<15}{'-':<19}{'-':<16}{'-':<6}")
            continue
        reached = abs(result["cost"] - optimum) < 1e-9
        conv = result["conv_iter"] if result["conv_iter"] else "-"
        conv_time = (fmt(result["final_cost"])
                     if result["final_cost"] is not None else "-")
        lines.append(
            f"  {name:<18}{fmt(result['cost']):<12}"
            f"{'Yes' if reached else 'No':<10}"
            f"{str(result['best_iter']):<15}{str(conv):<19}"
            f"{conv_time:<16}"
            f"{fmt(result['cost'] - optimum):<6}")
    return lines


def solve_test_case(title, block_lines, rng):
    """
    Parse, validate and solve one test case.
    Returns the list of output lines (results or a clear error message).
    """
    lines = ["=" * 70, title.upper(), "=" * 70]
    try:
        graph = parse_test_case(block_lines)
        lines += describe_graph(graph)

        print(f"\n{title}")
        source = prompt_node(graph, "source", graph["source"])
        dest = prompt_node(graph, "destination", graph["dest"])
        lines += ["", f"Source      : {node_label(graph, source)}",
                  f"Destination : {node_label(graph, dest)}", ""]

        if source == dest:           # nothing to optimise
            lines += ["Source and destination are the same department.",
                      "  0 minutes", f"  Path : {source}", ""]
            return lines

        optimum, optimal_path = dijkstra(graph, source, dest)
        if optimum is None:
            raise GraphInputError(
                f"source {source} and destination {dest} are disconnected; "
                "no route exists")

        lines += ["OPTIMAL REFERENCE RESULT",
                  f"  {fmt(optimum)} minutes",
                  f"  Path              : {format_path(optimal_path)}",
                  f"  Total Travel Time : "
                  f"{cost_breakdown(graph, optimal_path)}",
                  "  Algorithm         : Dijkstra's algorithm "
                  "(reference optimum)"]
        ties, tie_count = all_optimal_paths(graph, source, dest, optimum)
        lines.append(f"  Equally short paths : {tie_count}")
        lines += [f"    - {format_path(p)}" for p in ties]
        lines.append("")

        results = []
        for params in SCENARIOS:
            result = run_aco(graph, source, dest, params, rng)
            results.append((params, result))
            lines += describe_aco(graph, params, result, optimum) + [""]

        lines += describe_comparison(results, optimum)

        # Reliability: ACO is stochastic, so repeat it with other seeds.
        lines += ["", f"RELIABILITY OVER {RELIABILITY_RUNS} INDEPENDENT RUNS "
                      f"(seeds 0-{RELIABILITY_RUNS - 1})",
                  f"  {'Algorithm':<18}{'Best path optimal':<22}"
                  f"{'Colony ends on optimal path':<30}"]
        for params in SCENARIOS:
            best_ok, colony_ok = reliability_study(
                graph, source, dest, params, optimum, RELIABILITY_RUNS)
            lines.append(
                f"  {'ACO ' + params['name']:<18}"
                f"{f'{best_ok} / {RELIABILITY_RUNS}':<22}"
                f"{f'{colony_ok} / {RELIABILITY_RUNS}':<30}")
    except GraphInputError as error:
        lines += ["", f"ERROR: {error}"]
    lines.append("")
    return lines


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def main():
    """Read the input file, solve every test case and write the output."""
    input_file = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_INPUT_FILE
    output_file = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUTPUT_FILE
    rng = random.Random(RANDOM_SEED)    # replaced by the file's SEED if any

    output = ["PS13 - Smart Hospital Emergency Response Route Optimization "
              "Using ACO", f"Input file: {input_file}", ""]
    try:
        with open(input_file, "r", encoding="utf-8") as handle:
            raw_lines = handle.readlines()
        file_seed = find_seed(raw_lines)
        if file_seed is not None:
            rng = random.Random(file_seed)
        blocks = split_test_cases(raw_lines)
        if not blocks:
            raise GraphInputError("input file is empty")
        for title, block_lines in blocks:
            output += solve_test_case(title, block_lines, rng)
    except (OSError, UnicodeDecodeError) as error:
        output.append(f"ERROR: cannot read input file '{input_file}': {error}")
    except GraphInputError as error:
        output.append(f"ERROR: {error}")

    text = "\n".join(output) + "\n"
    try:
        with open(output_file, "w", encoding="utf-8") as handle:
            handle.write(text)
    except OSError as error:
        print(f"ERROR: cannot write output file '{output_file}': {error}")
    print()
    print(text)
    print(f"Results written to {output_file}")


if __name__ == "__main__":
    main()
