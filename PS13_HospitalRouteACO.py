#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
===============================================================================
 AIMLCZG557 - Assignment 1 - PS13
 Smart Hospital Emergency Response Route Optimization Using ACO
===============================================================================

What this program does
----------------------
The hospital is modelled as an UNDIRECTED WEIGHTED GRAPH:
    * node   = a department (integer id + name)
    * edge   = a corridor between two departments
    * weight = corridor travel time in minutes (must be > 0)

For every test case in the input file the program:
    1. Reads and validates the hospital graph (error handling for invalid
       node ids, zero/negative travel times, malformed lines, duplicate
       corridors, missing sections, disconnected source/destination ...).
    2. Accepts the source and destination dynamically at run time
       (the user is asked whether to use the values in the file or to type
       new ones for each test case).
    3. Runs Dijkstra's algorithm to obtain the reference optimum.
    4. Runs Ant Colony Optimization (ACO) with the two configurations given
       in the problem statement (Scenario 1 and Scenario 2).
    5. Compares ACO against Dijkstra (minimum travel time, convergence speed,
       optimality, dead-end ants, robustness over repeated runs).
    6. Writes everything to the output file (default: outputPS13.txt).

ACO summary
-----------
    Probability that an ant at node i moves to an unvisited neighbour j:

                   tau(i,j)^alpha * eta(i,j)^beta
        P(i,j) = -----------------------------------------
                  SUM over unvisited k of tau(i,k)^alpha * eta(i,k)^beta

        tau(i,j) = pheromone on corridor (i,j)
        eta(i,j) = heuristic desirability = 1 / travel_time(i,j)

    After all ants of an iteration have walked:
        Evaporation : tau(i,j) <- (1 - rho) * tau(i,j)          (all edges)
        Deposit     : tau(i,j) <- tau(i,j) + Q / L_k            (for every
                      ant k that reached the destination, on every corridor
                      of its path, where L_k is its total travel time)

    Ants never revisit a node within one path. An ant stops when it reaches
    the destination or when no unvisited neighbour is available (dead end).
    Dead-end ants deposit no pheromone.

Usage
-----
    python PS13_HospitalRouteACO.py [input_file] [output_file]

    input_file  defaults to inputPS13.txt
    output_file defaults to outputPS13.txt

Input file format (see inputPS13.txt for a full example)
-------------------------------------------------------
    # comment lines start with '#', blank lines are ignored
    SEED: 42                      (optional, global random seed)

    TESTCASE 1
    DEPARTMENTS
    0, Emergency Department
    1, Diagnostic Laboratory
    ...
    CORRIDORS
    0-1, 4
    0-2, 6
    ...
    SOURCE: 0
    DESTINATION: 5
    END

    Keywords are case-insensitive. A corridor may be written as
    "0-1, 4", "0 - 1 : 4", "0–1 4" or "0 1 4".
    SOURCE / DESTINATION may be omitted; they are then asked at run time.
===============================================================================
"""

import heapq
import math
import random
import re
import sys

# -----------------------------------------------------------------------------
# Configuration (values given in the problem statement)
# -----------------------------------------------------------------------------
DEFAULT_INPUT_FILE = "inputPS13.txt"
DEFAULT_OUTPUT_FILE = "outputPS13.txt"

ACO_SCENARIOS = [
    {"name": "Scenario 1", "num_ants": 10, "iterations": 100,
     "initial_pheromone": 1.0, "Q": 100.0,
     "alpha": 1.0, "beta": 2.0, "rho": 0.5},
    {"name": "Scenario 2", "num_ants": 10, "iterations": 100,
     "initial_pheromone": 1.0, "Q": 100.0,
     "alpha": 2.5, "beta": 1.0, "rho": 0.3},
]

DEFAULT_SEED = 42           # used when the input file gives no SEED
ROBUSTNESS_TRIALS = 30      # independent ACO runs per scenario (statistics)
STABLE_FRACTION = 0.8       # colony "stable" when >= 80% of ants use best route
MAX_PROMPT_ATTEMPTS = 3     # attempts allowed for typing a valid node id
MAX_LISTED_OPTIMAL_PATHS = 10
EPS = 1e-9                  # tolerance for comparing floating point times
ARROW = " → "          # " → "
LINE = "=" * 78
SUBLINE = "-" * 78


# -----------------------------------------------------------------------------
# Exceptions
# -----------------------------------------------------------------------------
class HospitalRouteError(Exception):
    """Base class for every error that this program reports to the user."""


class InputFormatError(HospitalRouteError):
    """The input file (or a test case inside it) is malformed."""


class GraphValidationError(HospitalRouteError):
    """The graph content is invalid (bad node id, bad travel time ...)."""


class NoPathError(HospitalRouteError):
    """Source and destination are not connected."""


# -----------------------------------------------------------------------------
# Small helpers
# -----------------------------------------------------------------------------
def fmt_time(value):
    """Format a travel time: 14.0 -> '14', 14.5 -> '14.5'."""
    if value is None or math.isinf(value):
        return "N/A"
    if abs(value - round(value)) < EPS:
        return str(int(round(value)))
    return f"{value:.2f}".rstrip("0").rstrip(".")


def fmt_minutes(value):
    """Format a duration with the correct singular/plural word."""
    text = fmt_time(value)
    return f"{text} minute" if text == "1" else f"{text} minutes"


def fmt_path(path):
    """Format a node path as '0 → 1 → 2'."""
    return ARROW.join(str(node) for node in path) if path else "N/A"


def fmt_named_path(path, departments):
    """Format a path using department names."""
    return ARROW.join(departments.get(n, str(n)) for n in path) if path else "N/A"


def parse_node_id(token):
    """Convert a token to a node id (non-negative integer) or return None."""
    token = token.strip()
    if re.fullmatch(r"\d+", token):
        return int(token)
    return None


def edge_key(u, v):
    """Undirected edge key: (smaller id, larger id)."""
    return (u, v) if u < v else (v, u)


# -----------------------------------------------------------------------------
# 1. Reading the input file
# -----------------------------------------------------------------------------
KEYWORD_TESTCASE = re.compile(r"^\s*TEST\s*CASE\b\s*[:#]?\s*(.*)$", re.IGNORECASE)
KEYWORD_END = re.compile(r"^\s*END\s*$", re.IGNORECASE)
KEYWORD_SEED = re.compile(r"^\s*SEED\s*[:=]?\s*(\S+)\s*$", re.IGNORECASE)
KEYWORD_DEPTS = re.compile(r"^\s*(DEPARTMENTS|HOSPITAL\s+DEPARTMENTS|NODES)\s*:?\s*$",
                           re.IGNORECASE)
KEYWORD_EDGES = re.compile(r"^\s*(CORRIDORS|EDGES|CORRIDOR\s+TRAVEL\s+TIMES.*)\s*:?\s*$",
                           re.IGNORECASE)
KEYWORD_ENDPOINT = re.compile(r"^\s*(SOURCE|DESTINATION)\s*[:=]?\s*(\S*)(.*)$",
                              re.IGNORECASE)
DEPT_LINE = re.compile(r"^\s*([^\s,:]+)\s*[,:]?\s*(.*?)\s*$")
EDGE_LINE = re.compile(r"^\s*([^\s\-,:]+)\s*(?:-|\s)\s*([^\s\-,:]+)\s*[,:]?\s*(\S+)\s*$")


def read_input_file(path):
    """
    Read the whole input file and split it into raw test-case blocks.

    Returns (blocks, global_seed, file_warnings) where each block is a dict
    {"name", "start_line", "lines": [(line_no, text), ...]}.
    Raises InputFormatError if the file cannot be read at all.
    """
    try:
        with open(path, "r", encoding="utf-8") as handle:
            raw_lines = handle.readlines()
    except FileNotFoundError:
        raise InputFormatError(f"Input file '{path}' was not found.")
    except UnicodeDecodeError:
        raise InputFormatError(f"Input file '{path}' is not a valid UTF-8 text file.")
    except OSError as exc:
        raise InputFormatError(f"Input file '{path}' could not be read: {exc}")

    blocks, warnings = [], []
    global_seed = None
    current = None

    for line_no, raw in enumerate(raw_lines, start=1):
        text = raw.split("#", 1)[0].strip()       # strip comments
        text = text.replace("﻿", "")          # strip a UTF-8 BOM if present
        if not text:
            continue

        start = KEYWORD_TESTCASE.match(text)
        if start:
            if current is not None:
                current["errors"].append(
                    f"line {current['start_line']}: test case has no END line "
                    f"(next TESTCASE found at line {line_no})")
                blocks.append(current)
            name = start.group(1).strip() or str(len(blocks) + 1)
            current = {"name": name, "start_line": line_no, "lines": [], "errors": []}
            continue

        if KEYWORD_END.match(text):
            if current is None:
                warnings.append(f"line {line_no}: END without a matching TESTCASE - ignored")
            else:
                blocks.append(current)
                current = None
            continue

        if current is None:
            seed_match = KEYWORD_SEED.match(text)
            if seed_match and re.fullmatch(r"-?\d+", seed_match.group(1)):
                global_seed = int(seed_match.group(1))
            else:
                warnings.append(f"line {line_no}: text outside any TESTCASE - ignored: '{text}'")
            continue

        current["lines"].append((line_no, text))

    if current is not None:
        current["errors"].append(f"line {current['start_line']}: test case has no END line")
        blocks.append(current)

    if not blocks:
        raise InputFormatError(f"Input file '{path}' contains no TESTCASE blocks.")
    return blocks, global_seed, warnings


def parse_test_case(block):
    """
    Turn one raw block into a validated test-case dictionary:
        {"name", "departments": {id: name}, "edges": [(u, v, w)],
         "source", "destination", "seed"}
    Every problem found is collected; if any exist a single
    InputFormatError / GraphValidationError listing all of them is raised.
    """
    format_errors = list(block["errors"])
    graph_errors = []
    departments, edges = {}, []
    seen_edges = {}
    source_token = dest_token = None
    seed = None
    section = None

    for line_no, text in block["lines"]:
        if KEYWORD_DEPTS.match(text):
            section = "DEPARTMENTS"
            continue
        if KEYWORD_EDGES.match(text):
            section = "CORRIDORS"
            continue

        endpoint = KEYWORD_ENDPOINT.match(text)
        if endpoint:
            token = endpoint.group(2)
            if not token:
                format_errors.append(f"line {line_no}: {endpoint.group(1).upper()} has no value")
            elif endpoint.group(1).upper() == "SOURCE":
                source_token = (line_no, token)
            else:
                dest_token = (line_no, token)
            section = None
            continue

        seed_match = KEYWORD_SEED.match(text)
        if seed_match:
            if re.fullmatch(r"-?\d+", seed_match.group(1)):
                seed = int(seed_match.group(1))
            else:
                format_errors.append(f"line {line_no}: SEED must be an integer")
            continue

        if section == "DEPARTMENTS":
            if text.split()[0].lower() == "node":       # tolerate a table header row
                continue
            match = DEPT_LINE.match(text)
            node = parse_node_id(match.group(1)) if match else None
            if node is None:
                bad_token = match.group(1) if match else text.split()[0]
                graph_errors.append(
                    f"line {line_no}: invalid node identifier '{bad_token}' "
                    f"(node ids must be non-negative integers)")
                continue
            if node in departments:
                graph_errors.append(f"line {line_no}: node {node} is declared twice")
                continue
            departments[node] = match.group(2) or f"Department {node}"

        elif section == "CORRIDORS":
            if text.split()[0].lower() == "edge":       # tolerate a table header row
                continue
            normalised = text.replace("–", "-").replace("—", "-")
            match = EDGE_LINE.match(normalised)
            if not match:
                format_errors.append(
                    f"line {line_no}: malformed corridor '{text}' "
                    f"(expected 'u-v, travel_time')")
                continue
            u_tok, v_tok, w_tok = match.groups()
            u, v = parse_node_id(u_tok), parse_node_id(v_tok)
            bad = [t for t, n in ((u_tok, u), (v_tok, v)) if n is None]
            if bad:
                graph_errors.append(
                    f"line {line_no}: invalid node identifier(s) {', '.join(bad)} in corridor '{text}'")
                continue
            try:
                weight = float(w_tok)
            except ValueError:
                format_errors.append(
                    f"line {line_no}: travel time '{w_tok}' is not a number")
                continue
            if not math.isfinite(weight):
                graph_errors.append(f"line {line_no}: travel time '{w_tok}' is not finite")
                continue
            if weight <= 0:
                graph_errors.append(
                    f"line {line_no}: corridor {u}-{v} has travel time {fmt_time(weight)}; "
                    f"travel times must be positive (> 0)")
                continue
            if u == v:
                graph_errors.append(f"line {line_no}: corridor {u}-{v} connects a node to itself")
                continue
            key = edge_key(u, v)
            if key in seen_edges:
                graph_errors.append(
                    f"line {line_no}: corridor {u}-{v} duplicates the corridor on line "
                    f"{seen_edges[key]} (the graph is undirected)")
                continue
            seen_edges[key] = line_no
            edges.append((u, v, weight, line_no))

        else:
            format_errors.append(f"line {line_no}: unexpected text '{text}' "
                                 f"(not inside DEPARTMENTS or CORRIDORS)")

    # ---- whole-test-case checks ---------------------------------------------
    if not departments:
        format_errors.append("no DEPARTMENTS section (or it is empty)")
    elif len(departments) < 2:
        graph_errors.append("the hospital needs at least two departments")
    if not edges and not any("corridor" in e for e in graph_errors + format_errors):
        format_errors.append("no CORRIDORS section (or it is empty)")

    for u, v, _, line_no in edges:
        missing = [n for n in (u, v) if n not in departments]
        if departments and missing:
            graph_errors.append(
                f"line {line_no}: corridor {u}-{v} uses undeclared node id(s) "
                f"{', '.join(map(str, missing))}")

    if format_errors or graph_errors:
        def line_of(message):
            found = re.match(r"line (\d+)", message)
            return int(found.group(1)) if found else math.inf
        messages = sorted(format_errors + graph_errors, key=line_of)
        error_class = InputFormatError if format_errors else GraphValidationError
        raise error_class("\n".join(messages))

    return {
        "name": block["name"],
        "departments": departments,
        "edges": [(u, v, w) for u, v, w, _ in edges],
        "source_token": source_token,
        "dest_token": dest_token,
        "seed": seed,
    }


# -----------------------------------------------------------------------------
# 2. Graph construction and checks
# -----------------------------------------------------------------------------
def build_graph(departments, edges):
    """Build the adjacency dictionary {node: {neighbour: travel_time}}."""
    graph = {node: {} for node in departments}
    for u, v, w in edges:
        graph[u][v] = w
        graph[v][u] = w          # undirected corridor
    return graph


def resolve_node(token, departments, role):
    """Validate a source/destination token and return its node id."""
    node = parse_node_id(str(token))
    if node is None:
        raise GraphValidationError(
            f"invalid {role} node identifier '{token}' (must be a non-negative integer)")
    if node not in departments:
        raise GraphValidationError(
            f"{role} node {node} does not exist (valid ids: "
            f"{', '.join(map(str, sorted(departments)))})")
    return node


def reachable_nodes(graph, start):
    """Breadth-first search: set of nodes reachable from start."""
    seen, frontier = {start}, [start]
    while frontier:
        node = frontier.pop()
        for nxt in graph[node]:
            if nxt not in seen:
                seen.add(nxt)
                frontier.append(nxt)
    return seen


# -----------------------------------------------------------------------------
# 3. Dijkstra's algorithm (reference optimum)
# -----------------------------------------------------------------------------
def dijkstra(graph, source):
    """
    Dijkstra's shortest path from source to every node.
    Returns (dist, prev). Ties are broken in favour of the predecessor
    relaxed last, which reproduces the reference paths in the problem
    statement; all equally short paths are listed separately.
    """
    dist = {node: math.inf for node in graph}
    prev = {node: None for node in graph}
    dist[source] = 0.0
    heap = [(0.0, source)]
    finalised = set()

    while heap:
        d, u = heapq.heappop(heap)
        if u in finalised:
            continue
        finalised.add(u)
        for v in sorted(graph[u]):
            if v in finalised:
                continue
            candidate = d + graph[u][v]
            if candidate < dist[v] - EPS:
                dist[v], prev[v] = candidate, u
                heapq.heappush(heap, (candidate, v))
            elif abs(candidate - dist[v]) <= EPS:
                prev[v] = u                       # equally short: tie-break
    return dist, prev


def reconstruct_path(prev, source, destination):
    """Follow predecessor links back from destination to source."""
    path, node = [], destination
    while node is not None:
        path.append(node)
        if node == source:
            return path[::-1]
        node = prev[node]
    return []


def all_optimal_paths(graph, dist, source, destination, limit=MAX_LISTED_OPTIMAL_PATHS):
    """
    List every shortest path (up to `limit`). Node p precedes v on some
    shortest path when dist[p] + w(p, v) == dist[v].
    """
    results = []

    def walk_back(node, suffix):
        if len(results) >= limit:
            return
        if node == source:
            results.append([source] + suffix)
            return
        for p in sorted(graph[node]):
            if abs(dist[p] + graph[p][node] - dist[node]) <= EPS:
                walk_back(p, [node] + suffix)

    if not math.isinf(dist[destination]):
        walk_back(destination, [])
    return results


# -----------------------------------------------------------------------------
# 4. Ant Colony Optimization
# -----------------------------------------------------------------------------
def construct_ant_path(graph, source, destination, pheromone, alpha, beta, rng):
    """
    One ant builds a path from source towards destination.
    Returns (path, travel_time, reached_destination).
    The ant never revisits a node and stops at a dead end.
    """
    path, visited = [source], {source}
    current, travel_time = source, 0.0

    while current != destination:
        candidates = [n for n in sorted(graph[current]) if n not in visited]
        if not candidates:                                   # dead end
            return path, travel_time, False

        weights = [(pheromone[edge_key(current, n)] ** alpha) *
                   ((1.0 / graph[current][n]) ** beta) for n in candidates]
        total = sum(weights)
        if total > 0 and math.isfinite(total):
            nxt = rng.choices(candidates, weights=weights, k=1)[0]   # roulette wheel
        else:
            nxt = rng.choice(candidates)                     # numeric safety net

        travel_time += graph[current][nxt]
        path.append(nxt)
        visited.add(nxt)
        current = nxt

    return path, travel_time, True


def run_aco(graph, source, destination, params, seed):
    """
    Run ACO with the given parameters. Returns a result dictionary:
        best_path, best_time, found_at (iteration the best time was first
        found), stable_from (first iteration from which >= STABLE_FRACTION
        of the ants follow a best-time route until the end), dead_ends,
        total_ants, history (best-so-far time after every iteration).
    """
    rng = random.Random(seed)
    alpha, beta, rho, q = params["alpha"], params["beta"], params["rho"], params["Q"]
    pheromone = {edge_key(u, v): params["initial_pheromone"]
                 for u in graph for v in graph[u]}

    best_path, best_time, found_at = None, math.inf, None
    dead_ends = 0
    history, completed_times_per_iter = [], []

    for iteration in range(1, params["iterations"] + 1):
        completed = []
        for _ in range(params["num_ants"]):
            path, travel_time, reached = construct_ant_path(
                graph, source, destination, pheromone, alpha, beta, rng)
            if reached:
                completed.append((path, travel_time))
            else:
                dead_ends += 1

        # Evaporation on every corridor
        for key in pheromone:
            pheromone[key] *= (1.0 - rho)

        # Deposit by every ant that reached the destination
        for path, travel_time in completed:
            deposit = q / travel_time
            for a, b in zip(path, path[1:]):
                pheromone[edge_key(a, b)] += deposit

        # Track the best route found so far
        for path, travel_time in completed:
            if travel_time < best_time - EPS:
                best_path, best_time, found_at = path, travel_time, iteration

        history.append(best_time)
        completed_times_per_iter.append([t for _, t in completed])

    # Colony stabilisation: first iteration after which (until the end) at
    # least STABLE_FRACTION of all ants used a best-time route.
    stable_from = None
    if best_path is not None:
        needed = STABLE_FRACTION * params["num_ants"]
        for index in range(len(completed_times_per_iter) - 1, -1, -1):
            on_best = sum(1 for t in completed_times_per_iter[index]
                          if abs(t - best_time) <= EPS)
            if on_best >= needed - EPS:
                stable_from = index + 1
            else:
                break

    return {
        "best_path": best_path,
        "best_time": best_time,
        "found_at": found_at,
        "stable_from": stable_from,
        "dead_ends": dead_ends,
        "total_ants": params["num_ants"] * params["iterations"],
        "history": history,
        "final_on_best": (sum(1 for t in completed_times_per_iter[-1]
                              if abs(t - best_time) <= EPS)
                          if completed_times_per_iter else 0),
    }


def robustness_study(graph, source, destination, params, optimum, base_seed, trials):
    """Repeat ACO `trials` times with different seeds and summarise."""
    hits, found_iters, stable_iters, best_times = 0, [], [], []
    for trial in range(1, trials + 1):
        result = run_aco(graph, source, destination, params, base_seed + trial)
        best_times.append(result["best_time"])
        if abs(result["best_time"] - optimum) <= EPS:
            hits += 1
            found_iters.append(result["found_at"])
        if result["stable_from"] is not None:
            stable_iters.append(result["stable_from"])
    finite = [t for t in best_times if not math.isinf(t)]
    return {
        "trials": trials,
        "hits": hits,
        "mean_found": sum(found_iters) / len(found_iters) if found_iters else None,
        "worst_found": max(found_iters) if found_iters else None,
        "mean_stable": sum(stable_iters) / len(stable_iters) if stable_iters else None,
        "stabilised_runs": len(stable_iters),
        "mean_best": sum(finite) / len(finite) if finite else math.inf,
        "worst_best": max(finite) if finite else math.inf,
    }


# -----------------------------------------------------------------------------
# 5. Run-time (dynamic) input of source and destination
# -----------------------------------------------------------------------------
def safe_input(prompt):
    """input() that returns None when no interactive input is available."""
    try:
        return input(prompt)
    except EOFError:
        return None


def ask_use_file_values():
    """Ask once whether the SOURCE/DESTINATION in the file should be used."""
    answer = safe_input("Use SOURCE/DESTINATION from the input file for every "
                        "test case? [Y/n]: ")
    if answer is None:
        print("(no keyboard input available - using values from the file)")
        return True
    return answer.strip().lower() not in ("n", "no")


def prompt_for_node(role, departments, default_token):
    """Ask the user for a node id; Enter keeps the value from the file."""
    default_text = f" [Enter = {default_token}]" if default_token is not None else ""
    for attempt in range(1, MAX_PROMPT_ATTEMPTS + 1):
        answer = safe_input(f"  Enter {role} node id{default_text}: ")
        if answer is None or answer.strip() == "":
            if default_token is None:
                raise GraphValidationError(f"no {role} node was provided")
            return resolve_node(default_token, departments, role)
        try:
            return resolve_node(answer.strip(), departments, role)
        except GraphValidationError as exc:
            remaining = MAX_PROMPT_ATTEMPTS - attempt
            print(f"  ! {exc}." + (f" {remaining} attempt(s) left." if remaining else ""))
    raise GraphValidationError(f"no valid {role} node entered after "
                               f"{MAX_PROMPT_ATTEMPTS} attempts")


def choose_endpoints(case, use_file_values):
    """Decide source and destination for a test case (file or keyboard)."""
    departments = case["departments"]
    src_tok = case["source_token"][1] if case["source_token"] else None
    dst_tok = case["dest_token"][1] if case["dest_token"] else None

    if use_file_values and src_tok is not None and dst_tok is not None:
        return (resolve_node(src_tok, departments, "source"),
                resolve_node(dst_tok, departments, "destination"))

    print(f"\nTest case {case['name']} - departments:")
    for node in sorted(departments):
        print(f"  {node}: {departments[node]}")
    source = prompt_for_node("source", departments, src_tok)
    destination = prompt_for_node("destination", departments, dst_tok)
    return source, destination


# -----------------------------------------------------------------------------
# 6. Processing one test case and building the report
# -----------------------------------------------------------------------------
def describe_params(p):
    return (f"ants={p['num_ants']}, iterations={p['iterations']}, "
            f"initial pheromone={p['initial_pheromone']}, Q={fmt_time(p['Q'])}, "
            f"alpha={p['alpha']}, beta={p['beta']}, rho={p['rho']}")


def aco_section(name, params, result, optimum, departments):
    """Report lines for one ACO scenario."""
    lines = [SUBLINE, f"ACO RESULT - {name.upper()}", f"Parameters      : {describe_params(params)}"]
    if result["best_path"] is None:
        lines.append("Best travel time: no ant reached the destination")
    else:
        optimal = abs(result["best_time"] - optimum) <= EPS
        lines += [
            f"Best travel time: {fmt_time(result['best_time'])} minutes",
            f"Path            : {fmt_path(result['best_path'])}",
            f"                  ({fmt_named_path(result['best_path'], departments)})",
            f"Reaches optimum : {'YES' if optimal else 'NO'} "
            f"(Dijkstra optimum = {fmt_time(optimum)} minutes"
            + ("" if optimal else f", gap = {fmt_minutes(result['best_time'] - optimum)}") + ")",
            f"Best found at   : iteration {result['found_at']}",
            "Colony stable   : " + (f"from iteration {result['stable_from']} "
                                    f"(>= {int(STABLE_FRACTION * 100)}% of ants on a best route)"
                                    if result["stable_from"] else "not reached within the run"),
            f"Final iteration : {result['final_on_best']}/{params['num_ants']} ants used a best route",
        ]
    lines.append(f"Dead-end ants   : {result['dead_ends']} of {result['total_ants']} ant walks")
    checkpoints = [1, 2, 3, 5, 10, 20, 50, params["iterations"]]
    trace = ", ".join(f"it{c}={fmt_time(result['history'][c - 1])}"
                      for c in checkpoints if c <= len(result["history"]))
    lines.append(f"Best-so-far     : {trace}")
    return lines


def comparison_section(optimum, dijkstra_path, aco_results, studies, trials):
    """Performance comparison table and data-driven observations."""
    lines = [SUBLINE, "PERFORMANCE COMPARISON",
             f"{'Method':<22}{'Best time':>10}{'Optimal':>9}{'Found at':>10}"
             f"{'Stable':>8}{'Dead ends':>11}",
             f"{'Dijkstra':<22}{fmt_time(optimum):>10}{'yes':>9}{'-':>10}{'-':>8}{'-':>11}"]
    for name, res in aco_results:
        optimal = res["best_path"] is not None and abs(res["best_time"] - optimum) <= EPS
        lines.append(f"{'ACO ' + name:<22}{fmt_time(res['best_time']):>10}"
                     f"{'yes' if optimal else 'no':>9}{str(res['found_at'] or '-'):>10}"
                     f"{str(res['stable_from'] or '-'):>8}"
                     f"{res['dead_ends']:>6}/{res['total_ants']:<4}")

    lines += ["", f"Robustness over {trials} independent runs per scenario (different seeds):",
              f"{'Method':<22}{'Optimal runs':>13}{'Mean found':>12}{'Worst found':>12}"
              f"{'Mean stable':>12}{'Mean best':>11}"]
    for name, st in studies:
        mean_found = f"{st['mean_found']:.1f}" if st["mean_found"] is not None else "-"
        worst_found = str(st["worst_found"]) if st["worst_found"] is not None else "-"
        mean_stable = f"{st['mean_stable']:.1f}" if st["mean_stable"] is not None else "-"
        lines.append(f"{'ACO ' + name:<22}{st['hits']:>6}/{st['trials']:<6}{mean_found:>12}"
                     f"{worst_found:>12}{mean_stable:>12}{fmt_time(st['mean_best']):>11}")
    lines.append("  (Mean/Worst found: iteration at which the optimum was first found, over the "
                 "runs that found it;")
    lines.append(f"   Mean stable: iteration from which >= {int(STABLE_FRACTION * 100)}% of ants "
                 "stayed on the colony's best route.)")

    # Observations computed from the numbers above (nothing hard-coded)
    lines += ["", "Observations:"]
    for name, res in aco_results:
        if res["best_path"] is None:
            lines.append(f"  * {name}: no ant reached the destination.")
        elif abs(res["best_time"] - optimum) <= EPS:
            same = res["best_path"] == dijkstra_path
            lines.append(f"  * {name} reached the optimal travel time of {fmt_time(optimum)} minutes"
                         + (" on the same path as Dijkstra." if same else
                            " on a different but equally short path."))
        else:
            lines.append(f"  * {name} stopped at {fmt_minutes(res['best_time'])}, "
                         f"{fmt_minutes(res['best_time'] - optimum)} above the optimum "
                         f"(premature convergence on a sub-optimal route).")

    (n1, s1), (n2, s2) = studies[0], studies[1]

    def compare(metric, label, lower_is_better=True, fmt="{:.1f}"):
        a, b = s1[metric], s2[metric]
        if a is None or b is None:
            return
        values = f"({n1}: {fmt.format(a)}, {n2}: {fmt.format(b)})"
        if abs(a - b) <= 0.05:
            lines.append(f"  * Both scenarios were about equal on {label} {values}.")
        else:
            winner = n1 if (a < b) == lower_is_better else n2
            lines.append(f"  * {winner} was better on {label} {values}.")

    compare("hits", f"reliability - runs reaching the optimum out of {trials}",
            lower_is_better=False, fmt="{}")
    compare("mean_found", "mean iteration at which the optimum was found")
    compare("mean_stable", "mean iteration at which the colony settled on one route")
    compare("mean_best", "mean best travel time over all runs", fmt="{:.2f}")
    return lines


def process_test_case(block, use_file_values, global_seed):
    """Process one test case; every error is caught and reported."""
    lines = [LINE, f"TEST CASE {block['name']}  (starts at input line {block['start_line']})", LINE]
    try:
        case = parse_test_case(block)
        departments = case["departments"]
        graph = build_graph(departments, case["edges"])
        source, destination = choose_endpoints(case, use_file_values)
        seed = case["seed"] if case["seed"] is not None else global_seed

        lines.append("Hospital departments:")
        lines += [f"  {n}: {departments[n]}" for n in sorted(departments)]
        lines.append(f"Corridors       : {len(case['edges'])} (undirected)")
        lines.append(f"Source          : {source} ({departments[source]})")
        lines.append(f"Destination     : {destination} ({departments[destination]})")
        lines.append(f"Random seed     : {seed}")
        lines.append("")

        if source == destination:
            lines += ["OPTIMAL REFERENCE RESULT", "0 minutes", f"Path: {source}",
                      "Source and destination are the same department - no travel needed; "
                      "ACO not run."]
            return lines

        if destination not in reachable_nodes(graph, source):
            raise NoPathError(
                f"department {destination} ({departments[destination]}) cannot be reached "
                f"from department {source} ({departments[source]}) - the graph is disconnected "
                f"between them, so neither Dijkstra nor ACO can find a route")

        dist, prev = dijkstra(graph, source)
        optimum = dist[destination]
        ref_path = reconstruct_path(prev, source, destination)
        optimal_paths = all_optimal_paths(graph, dist, source, destination)

        lines += [
            "OPTIMAL REFERENCE RESULT",
            f"{fmt_time(optimum)} minutes",
            f"Path: {fmt_path(ref_path)}",
            "Total Travel Time: " + " + ".join(
                fmt_time(graph[a][b]) for a, b in zip(ref_path, ref_path[1:]))
            + f" = {fmt_time(optimum)} minutes",
            "Algorithm: Dijkstra's algorithm (reference optimum)",
            f"Equally short paths found: {len(optimal_paths)}"
            + (" (list truncated)" if len(optimal_paths) >= MAX_LISTED_OPTIMAL_PATHS else ""),
        ]
        lines += [f"  - {fmt_path(p)}" for p in optimal_paths]

        aco_results, studies = [], []
        for params in ACO_SCENARIOS:
            result = run_aco(graph, source, destination, params, seed)
            aco_results.append((params["name"], result))
            lines += aco_section(params["name"], params, result, optimum, departments)
            studies.append((params["name"], robustness_study(
                graph, source, destination, params, optimum, seed, ROBUSTNESS_TRIALS)))

        lines += comparison_section(optimum, ref_path, aco_results, studies, ROBUSTNESS_TRIALS)

    except NoPathError as exc:
        lines += ["ERROR (disconnected source-destination pair):", f"  {exc}"]
    except InputFormatError as exc:
        lines += ["ERROR (malformed graph input) - test case skipped:"]
        lines += [f"  * {m}" for m in str(exc).splitlines()]
    except GraphValidationError as exc:
        lines += ["ERROR (invalid graph data) - test case skipped:"]
        lines += [f"  * {m}" for m in str(exc).splitlines()]
    return lines


# -----------------------------------------------------------------------------
# 7. Output
# -----------------------------------------------------------------------------
def write_output(path, lines):
    """Write the report to the output file (UTF-8) and echo it to the console."""
    text = "\n".join(lines) + "\n"
    try:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
    except OSError as exc:
        print(f"ERROR: could not write output file '{path}': {exc}")
        return False
    print(text)
    print(f"Results written to {path}")
    return True


# ---- Debug helper used during testing (commented out before submission) ----
# def debug_print_graph(graph):
#     """Print the adjacency dictionary - for testing only."""
#     for node in sorted(graph):
#         print(node, "->", graph[node])


def main(argv):
    try:
        sys.stdout.reconfigure(errors="replace")     # safe printing of '→' on any console
    except AttributeError:
        pass

    input_path = argv[1] if len(argv) > 1 else DEFAULT_INPUT_FILE
    output_path = argv[2] if len(argv) > 2 else DEFAULT_OUTPUT_FILE

    header = [LINE,
              "PS13 - Smart Hospital Emergency Response Route Optimization Using ACO",
              f"Input file : {input_path}",
              LINE]

    try:
        blocks, file_seed, warnings = read_input_file(input_path)
    except InputFormatError as exc:
        write_output(output_path, header + [f"FATAL ERROR: {exc}"])
        return 1

    global_seed = file_seed if file_seed is not None else DEFAULT_SEED
    report = header + [f"Test cases found: {len(blocks)}"]
    if warnings:
        report.append("Input file warnings:")
        report += [f"  * {w}" for w in warnings]
    report.append("")

    try:
        use_file_values = ask_use_file_values()
        for block in blocks:
            report += process_test_case(block, use_file_values, global_seed)
            report.append("")
    except KeyboardInterrupt:
        report.append("Run interrupted by the user - partial results written.")

    report.append(LINE)
    report.append("END OF REPORT")
    return 0 if write_output(output_path, report) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
