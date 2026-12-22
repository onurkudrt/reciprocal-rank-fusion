import time

search_result = dict[str, dict[str, float]]
search_metric_result = dict[str, float]

class RRF:
    def __init__(self, cutoff = 100, k = 60):
        self.cutoff = cutoff
        self.k = k

    def standard(self, *results: dict[str, dict[str, float]])-> tuple[search_result, search_metric_result]:
        """
        Combines two or more search results into a one search result with calculation time metrics.
        """
        fused, fusion_ms = {}, {}

        if len(results) < 2:
            raise ValueError("To calculate RRF, you must pass at least 2 result sets")

        for result in results:
            for q_id, docs in result.items():
                # Ensure given docs were ranked
                randked_docs = sorted(docs, key=docs.get, reverse=True)

                fused.setdefault(q_id, {})
                fusion_ms.setdefault(q_id, 0.0)
                t_start = time.perf_counter()
                for rank, doc_id in enumerate(randked_docs, start=1):
                    fused[q_id][doc_id] = fused[q_id].get(doc_id, 0.0) + (1 / (self.k + rank))
                fusion_ms[q_id] += (time.perf_counter() - t_start) * 1000.0

        for q_id in fused.keys():
            t0 = time.perf_counter()
            ranked = sorted(fused[q_id], key=lambda x: fused[q_id][x], reverse=True)[:self.cutoff]
            fused[q_id] = { doc_id: fused[q_id][doc_id] for doc_id in ranked }
            fusion_ms[q_id] += (time.perf_counter() - t0) * 1000.0

        return fused, fusion_ms
  
    def quota_protected(self, *results: search_result, guard_k: int = 5) -> tuple[search_result, search_metric_result]:
        """
        Merges the given two or more rank results by reserving `K` items on the top of the rank which are coming from first argument rank result with standard RRF.
        """
        fused, fused_ms = self.standard(*results)

        first_result = results[0]
        protected_fused, protected_fused_ms = {}, {}

        for q_id in fused:
            t0 = time.perf_counter()
            pinned_ids = list(first_result[q_id].keys())[:guard_k] if q_id in first_result else list()
            merged_ids = list(dict.fromkeys(pinned_ids + list(fused[q_id].keys())))[:self.cutoff]
            protected_fused[q_id] = {
                doc_id: fused[q_id][doc_id] + (first_result[q_id][doc_id] if doc_id in first_result[q_id] else float(0)) for doc_id in merged_ids
            }
            protected_fused_ms[q_id] = fused_ms[q_id] + (time.perf_counter() - t0) * 1000.0 
        return (protected_fused, protected_fused_ms)