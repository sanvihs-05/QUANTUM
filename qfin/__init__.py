"""qfin: noise-aware multi-scale quantum kernels for imbalanced financial classification,
and QAOA mixers for cardinality-constrained portfolio selection.

Note: qiskit-aer is never imported in the main process. On Windows the Aer wheel and
numpy/scikit-learn load conflicting OpenMP/BLAS runtimes, which segfaults. All Aer
simulation runs in a subprocess (qfin/aer_worker.py) with a clean import set.
"""
