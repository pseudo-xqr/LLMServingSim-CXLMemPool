
import random
import pandas as pd

from .scheduler import Scheduler
from .router import Router
from .memory_model import Device, GB_TO_BYTE
from .transfer_engine import TransferEngine, TransferProtocol
from .logger import get_logger


# ==============================================================================
# Allocation Strategies
# Mirrors mooncake-store/include/allocation_strategy.h
# ==============================================================================

class AllocationStrategy:
    """Base class for decode-instance selection strategies."""

    def allocate(self, decode_schedulers, excluded_inst_ids=None):
        raise NotImplementedError


class RandomAllocationStrategy(AllocationStrategy):
    def __init__(self, seed=42):
        self._rnd = random.Random(seed)

    def allocate(self, decode_schedulers, excluded_inst_ids=None):
        excluded = set(excluded_inst_ids or [])
        candidates = [s for s in decode_schedulers if s.instance_id not in excluded]
        if not candidates:
            # Best-effort fallback: ignore exclusions (mirrors Mooncake's
            # "may allocate fewer replicas if insufficient space" policy)
            candidates = list(decode_schedulers)
        return self._rnd.choice(candidates)


class FreeRatioFirstAllocationStrategy(AllocationStrategy):
    def allocate(self, decode_schedulers, excluded_inst_ids=None):
        excluded = set(excluded_inst_ids or [])
        candidates = [s for s in decode_schedulers if s.instance_id not in excluded]
        if not candidates:
            candidates = list(decode_schedulers)

        def free_ratio(sched):
            mem = sched.memory
            if mem.npu_mem == 0:
                return 0.0
            return (mem.npu_mem - mem.npu_used) / mem.npu_mem

        return max(candidates, key=free_ratio)


class MooncakeMasterService:
    def __init__(self, allocation_strategy="free_ratio_first", seed=42):
        # inst_id → {"total": bytes, "free": bytes, "node_id": int}
        self._segments = {}
        self._logger = get_logger(self.__class__)

        strat = allocation_strategy.lower().replace("_", "").replace("-", "")
        if strat == "random":
            self._strategy = RandomAllocationStrategy(seed=seed)
        elif strat in ("freeratiofirst", "freeratio"):
            self._strategy = FreeRatioFirstAllocationStrategy()
        else:
            raise ValueError(
                f"Unknown allocation_strategy '{allocation_strategy}'. "
                "Supported: 'random', 'free_ratio_first'"
            )
        self._logger.info(
            "MooncakeMasterService initialised with '%s' strategy",
            allocation_strategy,
        )

    # ------------------------------------------------------------------
    # Segment lifecycle  (mirrors MountSegment / PrepareUnmountSegment)
    # ------------------------------------------------------------------

    def mount_segment(self, inst_id, total_mem_bytes, node_id):
        """Register an instance into the master's segment registry.
        Called once during setup, mirrors MasterService::MountSegment().
        """
        self._segments[inst_id] = {
            "total": total_mem_bytes,
            "free": total_mem_bytes,  # fully free at registration time
            "node_id": node_id,
        }
        self._logger.info(
            "MountSegment: instance %d (node %d, %.1f GB)",
            inst_id,
            node_id,
            total_mem_bytes / GB_TO_BYTE,
        )

    def unmount_segment(self, inst_id):
        """Gracefully deregister an instance.
        Mirrors MasterService::PrepareUnmountSegment() + CommitUnmountSegment().
        """
        self._segments.pop(inst_id, None)
        self._logger.info("UnmountSegment: instance %d", inst_id)

    # ------------------------------------------------------------------
    # Memory state tracking  (mirrors QuerySegments / PutStart updates)
    # ------------------------------------------------------------------

    def update_free_memory(self, inst_id, free_bytes):
        """Directly update free memory for an instance."""
        if inst_id in self._segments:
            self._segments[inst_id]["free"] = max(free_bytes, 0)

    def get_free_ratio(self, inst_id):
        """Return the free/total memory ratio for the given instance."""
        seg = self._segments.get(inst_id)
        if seg is None or seg["total"] == 0:
            return 0.0
        return seg["free"] / seg["total"]

    def sync_from_scheduler(self, scheduler):
        inst_id = scheduler.instance_id
        if inst_id not in self._segments:
            return
        mem = scheduler.memory
        free_bytes = mem.npu_mem - mem.npu_used
        self.update_free_memory(inst_id, free_bytes)

    # ------------------------------------------------------------------
    # Allocation  (mirrors MasterService allocation path / GetReplicaList)
    # ------------------------------------------------------------------

    def allocate_decode_instance(self, decode_schedulers, excluded_inst_ids=None):
        chosen = self._strategy.allocate(decode_schedulers, excluded_inst_ids)
        self._logger.info(
            "Master allocated decode instance %d (free ratio %.3f)",
            chosen.instance_id,
            self.get_free_ratio(chosen.instance_id),
        )
        return chosen


class MooncakeScheduler(Scheduler):
    def __init__(self, *args, master_service=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.master_service = master_service
        # List of (Request, available_at_ns) pairs
        self.pending_kv_transfers = []
        self._mc_logger = get_logger(
            self.__class__,
            node_id=self.node_id,
            instance_id=self.instance_id,
        )

    # ------------------------------------------------------------------
    # KV transfer queue  (mirrors start_load_kv / get_finished)
    # ------------------------------------------------------------------

    def add_decode_with_transfer(self, req, transfer_latency_ns, current=0):
        req.comm_time = transfer_latency_ns
        available_at = current + transfer_latency_ns
        self.pending_kv_transfers.append((req, available_at))
        self._mc_logger.info(
            "Request #%d queued for KV transfer: %.0f ns latency, "
            "transfer starts at cycle %.0f, available at cycle %.0f",
            req.id,
            transfer_latency_ns,
            current,
            available_at,
        )

    def _drain_pending_kv_transfers(self, current):
        still_pending = []
        for req, available_at in self.pending_kv_transfers:
            if current >= available_at:
                # When prefix caching is enabled, memory is allocated through
                # the RadixCache event system (cache_unfinished_req → BlockStored
                # → apply_kv_cache_events) inside schedule_with_prefix.
                # A direct allocate here would double-count npu_used.
                if not self.enable_prefix_caching:
                    kv_size = self.memory.get_total_kv(req)
                    self.memory.allocate(kv_size, Device.NPU)
                self.request.append(req)
                self._mc_logger.info(
                    "Request #%d KV transfer complete "
                    "(available %.0f, current %.0f), promoted to queue",
                    req.id,
                    available_at,
                    current,
                )
            else:
                still_pending.append((req, available_at))
        self.pending_kv_transfers = still_pending

    # ------------------------------------------------------------------
    # Overrides
    # ------------------------------------------------------------------

    def schedule(self, current, sys, batch_id=-1):
        # Drain completed KV transfers before attempting to schedule
        if self.pd_type == "decode" and self.pending_kv_transfers:
            self._drain_pending_kv_transfers(current)

        result = super().schedule(current, sys, batch_id)

        # After scheduling on the primary NPU, sync memory state to master
        if self.master_service is not None and sys == self.start_npu:
            self.master_service.sync_from_scheduler(self)

        return result

    def is_request_empty(self):
        """
        The instance is considered done only when both:
          - The live request/inflight queues are empty (base check), AND
          - There are no pending KV transfers still in flight.
        This prevents premature simulation exit while KV is in transit.
        """
        return (
            super().is_request_empty()
            and len(self.pending_kv_transfers) == 0
        )


class MooncakeRouter(Router):
    # Intra-node local memcpy bandwidth (bytes/sec), ~4x200 Gb NVLink.
    _LOCAL_BW_BPS = 256e9

    def __init__(
        self,
        num_instances,
        schedulers,
        req_num,
        routing_policy="RR",
        master_service=None,
        transfer_engine=None,
        inst2node_mapping=None,
        seed=42,
        kvcache_balancing_threshold=1.5,
        token_throughput_ns=68_000.0,
    ):
        super().__init__(num_instances, schedulers, req_num, routing_policy, seed)
        self.master_service = master_service
        self.transfer_engine = transfer_engine
        self.inst2node_mapping = inst2node_mapping or {}
        self.kvcache_balancing_threshold = kvcache_balancing_threshold
        self.token_throughput_ns = token_throughput_ns

        # Pool of requests that have been initially assigned (RR) but not yet
        # dynamically re-routed.  Each entry is a tuple:
        #   (req_id, input_len, output_len, arrival_ns,
        #    input_hash_ids, output_hash_ids, rr_prefill_idx)
        self._routing_pool = []
        self._enable_prefix_caching = False
        self._is_init = True

        self._mc_logger = get_logger(self.__class__)


    def generate(self, path, enable_prefix_caching=False, is_init=True):
        path_abs = f'../{path}'
        data = pd.read_json(path_abs, lines=True)
        self._enable_prefix_caching = enable_prefix_caching
        self._is_init = is_init

        for index, row in data.iterrows():
            if index >= self.req_num:
                break

            input_length   = int(row['input_toks'])
            output_length  = int(row['input_toks'] + row['output_toks'])
            arrival_ns     = int(row['arrival_time_ns'])

            input_hash_ids  = list(row['input_tok_ids'])  if enable_prefix_caching else None
            output_hash_ids = list(row['output_tok_ids']) if enable_prefix_caching else None

            if index == 0:
                for sched in self.schedulers:
                    sched.first_arrival_time = arrival_ns

            # --- Initial RR assignment (maintains simulation termination semantics) ---
            rr_idx  = self.prefill_rr_counter % self.prefill_instances
            rr_sched = self.prefill_schedulers[rr_idx]
            self.prefill_rr_counter += 1

            if enable_prefix_caching:
                rr_sched.add_request(
                    [index, rr_sched.model, input_length, output_length,
                     arrival_ns, rr_sched.instance_id,
                     input_hash_ids, output_hash_ids],
                    is_init=is_init,
                )
            else:
                rr_sched.add_request(
                    [index, rr_sched.model, input_length, output_length,
                     arrival_ns, rr_sched.instance_id],
                    is_init=is_init,
                )

            # --- Store in routing pool for dynamic re-routing at arrival time ---
            self._routing_pool.append(
                (index, input_length, output_length, arrival_ns,
                 input_hash_ids, output_hash_ids, rr_idx)
            )

        for sched in self.schedulers:
            self.logger.info(
                "Initial RR: added %d requests to scheduler[%d] (%s)",
                len(sched.request), sched.instance_id, sched.pd_type,
            )

    # ------------------------------------------------------------------
    # route_pending_requests() — core Mooncake prefill routing algorithm
    # Called once per simulation tick from main.py before schedule().
    # ------------------------------------------------------------------

    def route_pending_requests(self, current):
        if not self._routing_pool:
            return

        still_pending = []
        for entry in self._routing_pool:
            (req_id, input_len, output_len, arrival_ns,
             input_hash_ids, output_hash_ids, rr_idx) = entry

            if arrival_ns > current:
                still_pending.append(entry)
                continue

            rr_sched = self.prefill_schedulers[rr_idx]

            # Select TTFT-optimal prefill instance using live cache state.
            # Pass rr_sched as preferred so ties resolve in favour of the
            # initial RR assignment, preventing all requests from piling up
            # on instance 0 when queue lengths are equal.
            optimal_sched, p2p_delay_ns, transfer_prefix_tokens = self._select_prefill_instance(
                input_len, input_hash_ids, preferred_sched=rr_sched
            )

            # Re-route if a better instance was found or P-to-P delay changes arrival
            if optimal_sched.instance_id != rr_sched.instance_id or p2p_delay_ns > 0:
                # Find the Request object in the RR scheduler's pending queue
                req_obj = None
                for i, req in enumerate(rr_sched.request):
                    if req.id == req_id:
                        req_obj = rr_sched.request.pop(i)
                        break

                if req_obj is not None:
                    # Materialize transferred prefix/KV blocks on destination
                    # prefill cache before this request is schedulable there.
                    if transfer_prefix_tokens > 0:
                        optimal_sched.memory.warm_primary_prefix_tokens(
                            input_hash_ids,
                            num_tokens=transfer_prefix_tokens,
                        )
                    # Apply P-to-P transfer delay: request can't start prefill
                    # until the KV blocks arrive from best_instance.
                    req_obj.p2p_transfer_time = p2p_delay_ns
                    req_obj.arrival     = arrival_ns + p2p_delay_ns
                    req_obj.instance_id = optimal_sched.instance_id

                    # Insert into optimal instance, maintaining arrival-time order
                    optimal_sched.request = self._insert_sorted(
                        optimal_sched.request, req_obj
                    )

                    self._mc_logger.info(
                        "Re-routed request #%d: inst %d → inst %d "
                        "(p2p_delay=%d ns, new_arrival=%d ns)",
                        req_id,
                        rr_sched.instance_id,
                        optimal_sched.instance_id,
                        p2p_delay_ns,
                        req_obj.arrival,
                    )
                # else: already scheduled on RR instance — leave it there

        self._routing_pool = still_pending

    def has_pending_requests(self):
        """True while there are requests still waiting in Mooncake's dynamic routing pool."""
        return len(self._routing_pool) > 0

    # ------------------------------------------------------------------
    # _select_prefill_instance — FindBestPrefixMatch + TTFT minimization
    # Mirrors Algorithm 1 from the Mooncake paper.
    # ------------------------------------------------------------------

    def _select_prefill_instance(self, input_len, input_hash_ids, preferred_sched=None):
        if len(self.prefill_schedulers) == 1:
            return self.prefill_schedulers[0], 0, 0

        # ----------------------------------------------------------
        # Step 1: FindBestPrefixMatch(P, block_keys)
        # Query each prefill instance's live NPU RadixCache to find
        # the longest matching prefix length.
        # ----------------------------------------------------------
        per_hit = {}          # instance_id → prefix hit length (tokens)
        best_len   = 0
        best_sched = None

        for sched in self.prefill_schedulers:
            hit = self._get_prefix_hit(sched, input_len, input_hash_ids)
            per_hit[sched.instance_id] = hit
            if hit > best_len:
                best_len   = hit
                best_sched = sched

        # ----------------------------------------------------------
        # Step 2: For each prefill instance p, estimate TTFT and
        # find the minimum.
        # ----------------------------------------------------------
        best_ttft         = float('inf')
        chosen            = None
        chosen_p2p_delay  = 0
        chosen_transfer_tokens = 0

        preferred_id = preferred_sched.instance_id if preferred_sched is not None else None

        for sched in self.prefill_schedulers:
            own_hit = per_hit[sched.instance_id]

            # P-to-P transfer consideration
            # (kvcache_balancing_threshold check from the paper)
            p2p_delay_ns   = 0
            effective_hit  = own_hit
            delta_tokens   = 0

            if (best_sched is not None
                    and best_sched.instance_id != sched.instance_id
                    and best_len > 0):
                ratio = best_len / max(own_hit, 1)
                if ratio > self.kvcache_balancing_threshold:
                    # Transfer the delta KV blocks from best_sched to sched
                    # before prefill.  The transfer time is modelled the same
                    # way as P-to-D: intra-node memcpy or inter-node RDMA/TCP.
                    delta_tokens = best_len - own_hit
                    p2p_delay_ns = self._p2p_transfer_latency(
                        best_sched.instance_id,
                        sched.instance_id,
                        delta_tokens,
                        sched.memory,
                    )
                    effective_hit = best_len   # after transfer, sched has best cache

            Ttransfer = p2p_delay_ns
            Tqueue    = self._estimate_queue_time(sched)
            Tprefill  = self._estimate_prefill_time(input_len, effective_hit)
            ttft      = Ttransfer + Tqueue + Tprefill

            # Prefer the RR-assigned instance on ties to avoid needless re-routing.
            # Only switch to a different instance when it is strictly cheaper.
            is_preferred = (preferred_id is not None and sched.instance_id == preferred_id)
            if ttft < best_ttft or (is_preferred and ttft == best_ttft):
                best_ttft        = ttft
                chosen           = sched
                chosen_p2p_delay = p2p_delay_ns
                # Warm only the transferred delta, not the full best_len.
                chosen_transfer_tokens = delta_tokens if p2p_delay_ns > 0 else 0

        if chosen is None:
            # Fallback (should never happen with ≥1 prefill instance)
            chosen           = self.prefill_schedulers[0]
            chosen_p2p_delay = 0
            chosen_transfer_tokens = 0

        return chosen, chosen_p2p_delay, chosen_transfer_tokens

    # ------------------------------------------------------------------
    # transfer_prefill_request — P-to-D routing
    # ------------------------------------------------------------------

    def transfer_prefill_request(self, requests, src_instance_id=None, current=0):
        for req in requests:
            # --- Step 1: select decode instance via master service ---
            if self.master_service is not None:
                excluded = [src_instance_id] if src_instance_id is not None else []
                chosen = self.master_service.allocate_decode_instance(
                    self.decode_schedulers, excluded_inst_ids=excluded
                )
            else:
                # Fallback: plain round-robin (original Router behaviour)
                idx = self.routing_fn(self.decode_rr_counter, self.decode_instances)
                chosen = self.decode_schedulers[idx]
                self.decode_rr_counter += 1

            dst_inst_id = chosen.instance_id

            # --- Step 2: compute P-to-D transfer latency ---
            latency_ns = 0
            if self.transfer_engine is not None:
                kv_size_bytes = chosen.memory.get_total_kv(req)
                src_node = self.inst2node_mapping.get(src_instance_id)
                dst_node = self.inst2node_mapping.get(dst_inst_id)

                if src_node is not None and src_node == dst_node:
                    # LOCAL_MEMCPY: intra-node via CPU DRAM (~256 GB/s)
                    latency_ns = int((kv_size_bytes / self._LOCAL_BW_BPS) * 1e9)
                else:
                    # Inter-node RDMA/TCP via TransferEngine
                    latency_ns = self.transfer_engine.transfer_latency_cycles(
                        kv_size_bytes
                    )

            # --- Step 3: enqueue with transfer latency on decode scheduler ---
            if isinstance(chosen, MooncakeScheduler):
                chosen.add_decode_with_transfer(req, latency_ns, current=current)
            else:
                # Fallback: immediate (non-Mooncake scheduler)
                chosen.add_decode(req)

    def _get_prefix_hit(self, sched, input_len, input_hash_ids):
        if (not self._enable_prefix_caching
                or input_hash_ids is None
                or not getattr(sched, 'enable_prefix_caching', False)):
            return 0

        memory = sched.memory
        primary_hit = memory.primary_prefix_hit(input_hash_ids, input_len)

        storage_hit = 0
        if getattr(memory, "prefix_storage", None) is not None and hasattr(memory, "second_tier_prefix_cache"):
            storage_hit = memory.second_tier_prefix_cache.match_prefix(
                input_hash_ids[:input_len]
            ).hit_length

        return max(primary_hit, storage_hit)

    def _estimate_queue_time(self, sched):
        queued_tokens = sum(
            max(req.input - getattr(req, 'prefix_cache_hit', 0), 1)
            for req in sched.request
            if getattr(req, 'is_init', True)
        )
        inflight_tokens = sum(batch.total_len for batch in sched.inflight)
        return (queued_tokens + inflight_tokens) * self.token_throughput_ns

    def _estimate_prefill_time(self, input_len, prefix_hit):
        # use token throughput
        effective_tokens = max(input_len - prefix_hit, 1)
        return effective_tokens * self.token_throughput_ns

    def _p2p_transfer_latency(self, src_inst_id, dst_inst_id, num_tokens, dst_memory):
        if num_tokens <= 0 or self.transfer_engine is None:
            return 0

        kv_bytes = dst_memory.get_kv(num_tokens)
        src_node = self.inst2node_mapping.get(src_inst_id)
        dst_node = self.inst2node_mapping.get(dst_inst_id)

        if src_node is not None and src_node == dst_node:
            return int((kv_bytes / self._LOCAL_BW_BPS) * 1e9)
        else:
            return self.transfer_engine.transfer_latency_cycles(kv_bytes)

    @staticmethod
    def _insert_sorted(request_list, req):
        """
        Insert `req` into `request_list` maintaining (arrival, id) sort order.
        Uses the same comparator as Scheduler._merge_by_arrival_id().
        """
        key = (req.arrival, req.id)
        lo, hi = 0, len(request_list)
        while lo < hi:
            mid = (lo + hi) // 2
            r = request_list[mid]
            if (r.arrival, r.id) <= key:
                lo = mid + 1
            else:
                hi = mid
        request_list.insert(lo, req)
        return request_list
