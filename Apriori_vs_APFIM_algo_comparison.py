import os
import sys
import time
import tracemalloc
import itertools
import threading
import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Set, Tuple, Optional
from tqdm.auto import tqdm

# Utility helpers
def load_dataset(filepath: str) -> List[List[int]]:
    transactions = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                items = list(map(int, line.split()))
                transactions.append(items)
    return transactions

def generate_synthetic_dataset(n_transactions=5000, n_items=100, avg_len=20, seed=42):
    import random
    random.seed(seed)
    db = []
    for _ in range(n_transactions):
        length = max(5, int(random.gauss(avg_len, 5)))
        items = sorted(random.sample(range(1, n_items + 1), min(length, n_items)))
        db.append(items)
    return db

# 1. CLASSICAL APRIORI ALGORITHM
class Apriori:
    def __init__(self, min_support: float):
        self.min_support = min_support
        self.frequent_itemsets: Dict = {}
        self.candidates_generated: int = 0
        self.db_scans: int = 0

    def _count_support(self, transactions, candidates):
        self.db_scans += 1
        counts = defaultdict(int)
        for trans in transactions:
            trans_set = frozenset(trans)
            for cand in candidates:
                if cand.issubset(trans_set):
                    counts[cand] += 1
        return counts

    def _generate_candidates(self, prev_frequent, k):
        candidates = set()
        items = list(prev_frequent)
        prev_set = set(prev_frequent)
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                union = items[i] | items[j]
                if len(union) == k:
                    if all(frozenset(sub) in prev_set
                           for sub in itertools.combinations(union, k - 1)):
                        candidates.add(union)
        self.candidates_generated += len(candidates)
        return list(candidates)

    def fit(self, transactions):
        n = len(transactions)
        min_count = math.ceil(self.min_support * n)

        self.db_scans += 1
        item_counts = defaultdict(int)
        for trans in transactions:
            for item in trans:
                item_counts[item] += 1

        frequent_k = [frozenset([item]) for item, cnt in item_counts.items()
                      if cnt >= min_count]
        for fs in frequent_k:
            self.frequent_itemsets[fs] = item_counts[next(iter(fs))]

        k = 2
        while frequent_k:
            candidates = self._generate_candidates(frequent_k, k)
            if not candidates:
                break
            counts = self._count_support(transactions, candidates)
            frequent_k = []
            for cand, cnt in counts.items():
                if cnt >= min_count:
                    self.frequent_itemsets[cand] = cnt
                    frequent_k.append(cand)
            k += 1
        return self

# 2. APFIM — ADAPTIVE PARALLEL FREQUENT ITEMSET MINING
class APFIM:
    def __init__(self, min_support: float, max_threads: Optional[int] = None):
        self.min_support = min_support
        self.max_threads = max_threads or os.cpu_count() or 4
        self.frequent_itemsets: Dict = {}
        self._lock = threading.Lock()
        self.threads_used: int = 1
        self.candidates_generated: int = 0

    def _compute_density(self, transactions):
        if not transactions:
            return 0.0
        avg_len = sum(len(t) for t in transactions) / len(transactions)
        items = set(item for t in transactions for item in t)
        return avg_len / len(items) if items else 0.0

    def _adaptive_thread_count(self, density):
        t = max(2, math.ceil(density * 2 * self.max_threads))
        return min(t, self.max_threads)

    def _build_tidlists(self, transactions, min_count):
        tidlists: Dict[int, Set[int]] = defaultdict(set)
        for tid, trans in enumerate(transactions):
            for item in trans:
                tidlists[item].add(tid)
        return {item: frozenset(tids) for item, tids in tidlists.items()
                if len(tids) >= min_count}

    def _mine_partition(self, prefix, prefix_tids, items_tids, min_count, results):
        for idx, (item, item_tids) in enumerate(items_tids):
            new_tids = prefix_tids & item_tids
            if len(new_tids) >= min_count:
                new_prefix = prefix | frozenset([item])
                results[new_prefix] = len(new_tids)
                self.candidates_generated += 1
                self._mine_partition(new_prefix, new_tids,
                                     items_tids[idx + 1:], min_count, results)

    def _merge_results(self, partial):
        with self._lock:
            self.frequent_itemsets.update(partial)

    def fit(self, transactions):
        n = len(transactions)
        min_count = math.ceil(self.min_support * n)

        density = self._compute_density(transactions)
        T = self._adaptive_thread_count(density)
        self.threads_used = T

        tidlists = self._build_tidlists(transactions, min_count)
        for item, tids in tidlists.items():
            self.frequent_itemsets[frozenset([item])] = len(tids)

        sorted_items = sorted(tidlists.items(), key=lambda x: len(x[1]), reverse=True)
        partitions = [[] for _ in range(T)]
        for i, (item, tids) in enumerate(sorted_items):
            partitions[i % T].append((item, tids))

        def mine_wrapper(pidx):
            partition = partitions[pidx]
            local_results = {}
            for idx, (item, item_tids) in enumerate(partition):
                pos = sorted_items.index((item, item_tids))
                suffix = sorted_items[pos + 1:]
                self._mine_partition(frozenset([item]), item_tids, suffix,
                                     min_count, local_results)
            return local_results

        with ThreadPoolExecutor(max_workers=T) as executor:
            futures = {executor.submit(mine_wrapper, i): i for i in range(T)}
            for future in as_completed(futures):
                self._merge_results(future.result())
        return self

# 3. BITMAP APRIORI (Optimization 1)
class BitmapApriori(Apriori):
    def __init__(self, min_support: float):
        super().__init__(min_support)
        self._bitmaps: Dict[int, int] = {}

    def _build_bitmaps(self, transactions):
        bitmaps = defaultdict(int)
        for tid, trans in enumerate(transactions):
            for item in trans:
                bitmaps[item] |= (1 << tid)
        self._bitmaps = dict(bitmaps)

    def _bitmap_support(self, itemset):
        iterator = iter(itemset)
        first = next(iterator)
        if first not in self._bitmaps:
            return 0
        result = self._bitmaps[first]
        for item in iterator:
            if item not in self._bitmaps:
                return 0
            result &= self._bitmaps[item]
        return bin(result).count('1')

    def _count_support(self, transactions, candidates):
        self.db_scans += 1
        return {cand: self._bitmap_support(cand) for cand in candidates}

    def fit(self, transactions):
        self._build_bitmaps(transactions)
        n = len(transactions)
        min_count = math.ceil(self.min_support * n)

        frequent_k = []
        for item, bmp in self._bitmaps.items():
            cnt = bin(bmp).count('1')
            if cnt >= min_count:
                fs = frozenset([item])
                self.frequent_itemsets[fs] = cnt
                frequent_k.append(fs)

        k = 2
        while frequent_k:
            candidates = self._generate_candidates(frequent_k, k)
            if not candidates:
                break
            counts = self._count_support(transactions, candidates)
            frequent_k = []
            for cand, cnt in counts.items():
                if cnt >= min_count:
                    self.frequent_itemsets[cand] = cnt
                    frequent_k.append(cand)
            k += 1
        return self

# 4. APFIM OPTIMIZED (Optimization 2)
class APFIM_Optimized(APFIM):
    DEPTH_THRESHOLD = 50

    def _mine_partition_dynamic(self, prefix, prefix_tids, items_tids,
                                 min_count, results, depth=0):
        for idx, (item, item_tids) in enumerate(items_tids):
            new_tids = prefix_tids & item_tids
            if len(new_tids) >= min_count:
                new_prefix = prefix | frozenset([item])
                results[new_prefix] = len(new_tids)
                self.candidates_generated += 1
                suffix = items_tids[idx + 1:]
                if suffix:
                    self._mine_partition_dynamic(new_prefix, new_tids, suffix,
                                                  min_count, results, depth + 1)

    def fit(self, transactions):
        n = len(transactions)
        min_count = math.ceil(self.min_support * n)

        density = self._compute_density(transactions)
        T = self._adaptive_thread_count(density)
        self.threads_used = T

        tidlists = self._build_tidlists(transactions, min_count)
        for item, tids in tidlists.items():
            self.frequent_itemsets[frozenset([item])] = len(tids)

        sorted_items = sorted(tidlists.items(), key=lambda x: len(x[1]), reverse=True)
        cumulative = [0] * T
        partitions = [[] for _ in range(T)]
        for item, tids in sorted_items:
            min_idx = cumulative.index(min(cumulative))
            partitions[min_idx].append((item, tids))
            cumulative[min_idx] += len(tids)

        def mine_wrapper(pidx):
            partition = partitions[pidx]
            local_results = {}
            for idx, (item, item_tids) in enumerate(partition):
                pos = next(i for i, (it, _) in enumerate(sorted_items) if it == item)
                suffix = sorted_items[pos + 1:]
                self._mine_partition_dynamic(frozenset([item]), item_tids,
                                              suffix, min_count, local_results)
            return local_results

        avg_part = len(sorted_items) / max(T, 1)
        effective_T = T if avg_part >= self.DEPTH_THRESHOLD else max(2, T // 2)
        self.threads_used = effective_T

        with ThreadPoolExecutor(max_workers=effective_T) as executor:
            futures = {executor.submit(mine_wrapper, i): i for i in range(T)}
            for future in as_completed(futures):
                self._merge_results(future.result())
        return self

# EXPERIMENT RUNNER
def measure(algo_class, transactions: List[List[int]],
            min_support: float, **kwargs) -> dict:
    n_trials = 1 if len(transactions) > 5_000 else 3

    times, mems = [], []
    result = None

    for _ in range(n_trials):
        tracemalloc.start()
        t0 = time.perf_counter()

        algo = algo_class(min_support=min_support, **kwargs)
        algo.fit(transactions)

        elapsed = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        times.append(elapsed)
        mems.append(peak)
        result = algo

    return {
        'time_ms'     : (sum(times) / len(times)) * 1000,
        'peak_mem_mb' : (sum(mems)  / len(mems))  / (1024 * 1024),
        'n_frequent'  : len(result.frequent_itemsets),
        'n_candidates': getattr(result, 'candidates_generated', 'N/A'),
        'threads_used': getattr(result, 'threads_used', 1),
        'n_trials'    : n_trials,
    }

def run_experiments(transactions, dataset_name, min_supports):
    tqdm.write(f"\n{'='*78}")
    tqdm.write(f"Dataset: {dataset_name}  |  Transactions: {len(transactions)}")
    tqdm.write(f"{'='*78}")

    hdr = (f"{'Algorithm':<22} {'σ':>6} {'Time(ms)':>10} {'Mem(MB)':>9} "
           f"{'FreqSets':>10} {'Cands':>10} {'Worker':>8} {'Trials':>7}")
    tqdm.write(hdr)
    tqdm.write('-' * len(hdr))

    algos = [
        ("Apriori",         Apriori,         {}),
        ("BitmapApriori",   BitmapApriori,   {}),
        ("APFIM",           APFIM,           {}),
        ("APFIM_Optimized", APFIM_Optimized, {}),
    ]

    results = []
    for minsup in tqdm(min_supports, desc="σ thresholds", leave=False):
        for algo_name, algo_class, kwargs in algos:
            try:
                res = measure(algo_class, transactions, minsup, **kwargs)
                results.append({'algorithm': algo_name, 'min_support': minsup, **res})
                tqdm.write(
                    f"{algo_name:<22} {minsup:>6.0%} {res['time_ms']:>10.1f} "
                    f"{res['peak_mem_mb']:>9.2f} {res['n_frequent']:>10} "
                    f"{str(res['n_candidates']):>10} {str(res['threads_used']):>8} "
                    f"{res['n_trials']:>7}"
                )
            except Exception as e:
                tqdm.write(f"{algo_name:<22} {minsup:>6.0%}  ERROR: {e}")
    return results

def compute_speedup(results):
    tqdm.write("\n── Speedup vs Apriori ──")
    apriori_t = {r['min_support']: r['time_ms']
                 for r in results if r['algorithm'] == 'Apriori'}
    for r in results:
        if r['algorithm'] != 'Apriori' and r['min_support'] in apriori_t:
            base = apriori_t[r['min_support']]
            if r['time_ms'] > 0:
                tqdm.write(f"  {r['algorithm']:<22} σ={r['min_support']:.0%}  "
                           f"{base / r['time_ms']:>6.2f}×")

# MAIN
if __name__ == '__main__':
    print("=" * 78)
    print("Comparison of the Algos.....\nApriori and APFIM")
    print("=" * 78)

    dataset_configs = [
        ("Connect",   "connect.dat",   [0.95, 0.97, 0.99]),
        ("Chess",     "chess.dat",     [0.40, 0.60, 0.80]),
        ("Accidents", "accidents.dat", [0.60, 0.70, 0.80]),
    ]

    all_results = {}
    for ds_name, fname, thresholds in tqdm(dataset_configs, desc="Datasets"):
        if os.path.exists(fname):
            transactions = load_dataset(fname)
            tqdm.write(f"\n[LOADED] {ds_name}: {len(transactions)} transactions")
        else:
            tqdm.write(f"\n[{ds_name}] '{fname}' not found — using synthetic data.")
            transactions = generate_synthetic_dataset(
                n_transactions=3000,
                n_items=80 if ds_name != "Accidents" else 120,
                avg_len=35 if ds_name in ("Chess", "Connect") else 25
            )

        results = run_experiments(transactions, ds_name, thresholds)
        all_results[ds_name] = results
        compute_speedup(results)

    print("\n" + "=" * 78)
    print(" Summary for all components")
    print("=" * 78)
    for ds_name, results in all_results.items():
        apriori_times = [r['time_ms'] for r in results if r['algorithm'] == 'Apriori']
        if not apriori_times:
            continue
        base_avg = sum(apriori_times) / len(apriori_times)
        print(f"\n  Dataset: {ds_name}")
        for algo in sorted(set(r['algorithm'] for r in results
                               if r['algorithm'] != 'Apriori')):
            t_list = [r['time_ms'] for r in results if r['algorithm'] == algo]
            if t_list:
                avg = sum(t_list) / len(t_list)
                print(f"    {algo:<24} avg speedup: {base_avg/avg:.2f}×")

    print("\nDone.")