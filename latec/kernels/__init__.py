"""Triton kernels of the GNN codec (CUDA only).

Stage, gate and glue kernels match their torch references bit for bit; the fused
forward (``triton_gnn``) does not, so the stream records which one ran (``fwd``)."""
