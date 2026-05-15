class TransferProtocol:
    TCP = "tcp"
    RDMA= "rdma"
    CXL = "cxl"

class TransferEngine:
    """
    Models MoonCake's Transfer Engine: KV cache movement between P and D pools.
    Bandwidth values from MoonCake paper (GB/s):
      - TCP:  ~20 GB/s  (baseline)
      - RDMA: ~87 GB/s  (4x200Gbps RoCE)
      - CXL:  ~200 GB/s (shared memory)
    """
    BANDWIDTH = {
        TransferProtocol.TCP:  20e9,   # bytes/sec
        TransferProtocol.RDMA: 87e9,
        TransferProtocol.CXL:  200e9,
    }

    def __init__(self, protocol=TransferProtocol.RDMA, freq=1e9):
        self.bw = self.BANDWIDTH[protocol]
        self.freq = freq   # simulator ticks per second

    def transfer_latency_cycles(self, kv_bytes: int) -> int:
        """Returns transfer time in simulator cycles (ns)."""
        seconds = kv_bytes / self.bw
        return int(seconds * self.freq)
    